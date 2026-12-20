/*
 * packer.c — Bare-Metal C11 GGUF v3 -> 4KB-Aligned NVMe Packer for Qwen4-35B-A3B
 *
 * Splits Shard 1 (18.03 GiB) into:
 *   1) qwen4_fixed.bin   (~2.57 GiB): metadata + CPU tokenizer + 256B-aligned fixed GPU slab
 *                                     (globals + L0..L39, token_embd at 4KB-aligned tail,
 *                                      plus optional L40 MTP fixed slab)
 *   2) qwen4_experts.bin (~15.45 GiB): 4KB-aligned contiguous [gate|up|down] per (layer, expert)
 *
 * Shard 2 (10.73 GiB PLE n-gram table) is indexed IN-PLACE with ZERO disk duplication.
 */

#include "qwen4_config.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/stat.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void die(const char *msg) {
    fprintf(stderr, "FATAL: %s (errno=%d: %s)\n", msg, errno, strerror(errno));
    exit(1);
}

/* Safe exact pread / pwrite loops for large files */
static void pread_exact(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t rem = n;
    while (rem > 0) {
        size_t chunk = rem > (128ULL << 20) ? (128ULL << 20) : rem;
        ssize_t r = pread(fd, p, chunk, (off_t)off);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            die("pread_exact failed");
        }
        p += r;
        off += (uint64_t)r;
        rem -= (size_t)r;
    }
}

static void write_exact(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = n;
    while (rem > 0) {
        size_t chunk = rem > (128ULL << 20) ? (128ULL << 20) : rem;
        ssize_t w = write(fd, p, chunk);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            die("write_exact failed");
        }
        p += w;
        rem -= (size_t)w;
    }
}

static void pwrite_exact(int fd, const void *buf, size_t n, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = n;
    while (rem > 0) {
        ssize_t w = pwrite(fd, p, rem, (off_t)off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            die("pwrite_exact failed");
        }
        p += w;
        off += (uint64_t)w;
        rem -= (size_t)w;
    }
}

static void write_zeros(int fd, size_t n) {
    static uint8_t zbuf[65536];
    while (n > 0) {
        size_t c = n > sizeof(zbuf) ? sizeof(zbuf) : n;
        write_exact(fd, zbuf, c);
        n -= c;
    }
}

/* Buffered sequential reader for GGUF header parsing */
typedef struct {
    FILE *fp;
} GgufReader;

static void gr_read(GgufReader *r, void *dst, size_t n) {
    if (fread(dst, 1, n, r->fp) != n) die("GGUF unexpected EOF");
}
static uint32_t gr_u32(GgufReader *r) { uint32_t v; gr_read(r, &v, 4); return v; }
static int32_t  gr_i32(GgufReader *r) { int32_t  v; gr_read(r, &v, 4); return v; }
static uint64_t gr_u64(GgufReader *r) { uint64_t v; gr_read(r, &v, 8); return v; }

static char *gr_str_alloc(GgufReader *r, uint64_t *out_len) {
    uint64_t len = gr_u64(r);
    char *s = (char *)malloc(len + 1);
    if (!s) die("oom gr_str_alloc");
    if (len > 0) gr_read(r, s, len);
    s[len] = '\0';
    if (out_len) *out_len = len;
    return s;
}

static void gr_skip_str(GgufReader *r) {
    uint64_t len = gr_u64(r);
    if (fseeko(r->fp, (off_t)len, SEEK_CUR) != 0) die("fseeko skip str");
}

static size_t gguf_scalar_size(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3:         return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static void gr_skip_val(GgufReader *r, uint32_t vt) {
    size_t sz = gguf_scalar_size(vt);
    if (sz > 0) {
        if (fseeko(r->fp, (off_t)sz, SEEK_CUR) != 0) die("fseeko scalar");
        return;
    }
    if (vt == 8) {
        gr_skip_str(r);
        return;
    }
    if (vt == 9) {
        uint32_t et = gr_u32(r);
        uint64_t n  = gr_u64(r);
        size_t esz = gguf_scalar_size(et);
        if (esz > 0) {
            if (fseeko(r->fp, (off_t)(n * esz), SEEK_CUR) != 0) die("fseeko array");
        } else {
            for (uint64_t i = 0; i < n; i++) gr_skip_val(r, et);
        }
        return;
    }
    fprintf(stderr, "Unknown GGUF vtype %u\n", vt);
    exit(1);
}

/* Fast exact IEEE-754 float32 -> float16 conversion (round to nearest-even) */
static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000U;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round = (mant >> (shift - 1)) & 1U;
        return (uint16_t)(sign | ((mant >> shift) + round));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if ((mant & 0x1FFFU) > 0x1000U || ((mant & 0x1FFFU) == 0x1000U && (h & 1U))) h++;
    return (uint16_t)h;
}

/* Parsed GGUF tensor entry */
typedef struct {
    char     name[64];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint64_t rel_offset;
    uint64_t abs_offset;
    uint64_t nbytes;
    int32_t  layer;      /* -1 = global, 0..40 = blk.L */
    int32_t  slot;       /* enum Q4TensorSlot, or -1 if expert/map */
    int32_t  exp_kind;   /* 0=fixed, 1..3=gate/up/down_lo, 4..6=gate/up/down_hi, 7..10=gu/dn map lo/hi */
    void    *synth_data; /* Optional synthetic/transformed data in RAM instead of reading Shard 1 */
} GgufTensor;

static void classify_tensor(GgufTensor *t) {
    t->layer = -1;
    t->slot = -1;
    t->exp_kind = 0;

    const char *suffix = t->name;
    if (strncmp(t->name, "blk.", 4) == 0) {
        char *endp = NULL;
        long lv = strtol(t->name + 4, &endp, 10);
        if (!endp || *endp != '.' || lv < 0 || lv >= Q4_N_LAYERS_ALL) {
            fprintf(stderr, "Unexpected blk layer name: %s\n", t->name);
            exit(1);
        }
        t->layer = (int32_t)lv;
        suffix = endp + 1;
    }

    if (t->layer == -1) {
        if      (strcmp(suffix, "token_embd.weight") == 0)     t->slot = Q4_SLOT_TOKEN_EMBD;
        else if (strcmp(suffix, "output.weight") == 0)         t->slot = Q4_SLOT_OUTPUT;
        else if (strcmp(suffix, "output_hi.weight") == 0)      t->slot = Q4_SLOT_OUTPUT_HI;
        else if (strcmp(suffix, "output_lo.weight") == 0)      t->slot = Q4_SLOT_OUTPUT_LO;
        else if (strcmp(suffix, "output_inv_perm") == 0)       t->slot = Q4_SLOT_OUTPUT_FWD_PERM;
        else if (strcmp(suffix, "output_hc_norm.weight") == 0) t->slot = Q4_SLOT_OUTPUT_HC_NORM;
        else if (strcmp(suffix, "output_hc_down.weight") == 0) t->slot = Q4_SLOT_OUTPUT_HC_DOWN;
        else if (strcmp(suffix, "output_hc_up.weight") == 0)   t->slot = Q4_SLOT_OUTPUT_HC_UP;
        else {
            fprintf(stderr, "Unrecognized global tensor: %s\n", t->name);
            exit(1);
        }
        return;
    }

    /* MoE routed experts (streamed from NVMe) + TernaryNet mixed-tier stacks & maps */
    if      (strcmp(suffix, "ffn_gate_exps.weight") == 0)    { t->exp_kind = 1;  return; }
    else if (strcmp(suffix, "ffn_up_exps.weight") == 0)      { t->exp_kind = 2;  return; }
    else if (strcmp(suffix, "ffn_down_exps.weight") == 0)    { t->exp_kind = 3;  return; }
    else if (strcmp(suffix, "ffn_gate_exps_hi.weight") == 0) { t->exp_kind = 4;  return; }
    else if (strcmp(suffix, "ffn_up_exps_hi.weight") == 0)   { t->exp_kind = 5;  return; }
    else if (strcmp(suffix, "ffn_down_exps_hi.weight") == 0) { t->exp_kind = 6;  return; }
    else if (strcmp(suffix, "ffn_gu_map_lo.weight") == 0)    { t->exp_kind = 7;  return; }
    else if (strcmp(suffix, "ffn_gu_map_hi.weight") == 0)    { t->exp_kind = 8;  return; }
    else if (strcmp(suffix, "ffn_down_map_lo.weight") == 0)  { t->exp_kind = 9;  return; }
    else if (strcmp(suffix, "ffn_down_map_hi.weight") == 0)  { t->exp_kind = 10; return; }

    /* Fixed per-layer tensors */
    if      (strcmp(suffix, "hc_attn_norm.weight") == 0)        t->slot = Q4_SLOT_HC_ATTN_NORM;
    else if (strcmp(suffix, "hc_attn_down_inject.weight") == 0) t->slot = Q4_SLOT_HC_ATTN_DOWN_INJECT;
    else if (strcmp(suffix, "hc_attn_up.weight") == 0)          t->slot = Q4_SLOT_HC_ATTN_UP;
    else if (strcmp(suffix, "hc_ffn_norm.weight") == 0)         t->slot = Q4_SLOT_HC_FFN_NORM;
    else if (strcmp(suffix, "hc_ffn_down_inject.weight") == 0)  t->slot = Q4_SLOT_HC_FFN_DOWN_INJECT;
    else if (strcmp(suffix, "hc_ffn_up.weight") == 0)           t->slot = Q4_SLOT_HC_FFN_UP;
    else if (strcmp(suffix, "ffn_gate_inp.weight") == 0)        t->slot = Q4_SLOT_FFN_GATE_INP;
    else if (strcmp(suffix, "ffn_gate_inp_shexp.weight") == 0)  t->slot = Q4_SLOT_FFN_GATE_INP_SHEXP;
    else if (strcmp(suffix, "ffn_gate_shexp.weight") == 0)      t->slot = Q4_SLOT_FFN_GATE_SHEXP;
    else if (strcmp(suffix, "ffn_up_shexp.weight") == 0)        t->slot = Q4_SLOT_FFN_UP_SHEXP;
    else if (strcmp(suffix, "ffn_down_shexp.weight") == 0)      t->slot = Q4_SLOT_FFN_DOWN_SHEXP;
    else if (strcmp(suffix, "attn_qkv_gate.weight") == 0)       t->slot = Q4_SLOT_ATTN_QKV_GATE;
    else if (strcmp(suffix, "ssm_beta_alpha.weight") == 0)      t->slot = Q4_SLOT_SSM_BETA_ALPHA;
    else if (strcmp(suffix, "ssm_conv1d.weight") == 0)          t->slot = Q4_SLOT_SSM_CONV1D;
    else if (strcmp(suffix, "ssm_a") == 0)                      t->slot = Q4_SLOT_SSM_A;
    else if (strcmp(suffix, "ssm_dt.bias") == 0)                t->slot = Q4_SLOT_SSM_DT_BIAS;
    else if (strcmp(suffix, "ssm_norm.weight") == 0)            t->slot = Q4_SLOT_SSM_NORM;
    else if (strcmp(suffix, "ssm_out.weight") == 0)             t->slot = Q4_SLOT_SSM_OUT;
    else if (strcmp(suffix, "attn_q.weight") == 0)              t->slot = Q4_SLOT_ATTN_Q;
    else if (strcmp(suffix, "attn_k.weight") == 0)              t->slot = Q4_SLOT_ATTN_K;
    else if (strcmp(suffix, "attn_v.weight") == 0)              t->slot = Q4_SLOT_ATTN_V;
    else if (strcmp(suffix, "attn_q_norm.weight") == 0)         t->slot = Q4_SLOT_ATTN_Q_NORM;
    else if (strcmp(suffix, "attn_k_norm.weight") == 0)         t->slot = Q4_SLOT_ATTN_K_NORM;
    else if (strcmp(suffix, "attn_output.weight") == 0)         t->slot = Q4_SLOT_ATTN_OUTPUT;
    else if (strcmp(suffix, "indexer.q_proj.weight") == 0)      t->slot = Q4_SLOT_IDX_Q_PROJ;
    else if (strcmp(suffix, "indexer.k_proj.weight") == 0)      t->slot = Q4_SLOT_IDX_K_PROJ;
    else if (strcmp(suffix, "indexer.q_norm.weight") == 0)      t->slot = Q4_SLOT_IDX_Q_NORM;
    else if (strcmp(suffix, "indexer.k_norm.weight") == 0)      t->slot = Q4_SLOT_IDX_K_NORM;
    else if (strcmp(suffix, "ple_key.weight") == 0)             t->slot = Q4_SLOT_PLE_KEY;
    else if (strcmp(suffix, "ple_value.weight") == 0)           t->slot = Q4_SLOT_PLE_VALUE;
    else if (strcmp(suffix, "ple_conv1d.weight") == 0)          t->slot = Q4_SLOT_PLE_CONV1D;
    else if (strcmp(suffix, "ple_norm_conv.weight") == 0)       t->slot = Q4_SLOT_PLE_NORM_CONV;
    else if (strcmp(suffix, "ple_norm_key.weight") == 0)        t->slot = Q4_SLOT_PLE_NORM_KEY;
    else if (strcmp(suffix, "ple_norm_query.weight") == 0)      t->slot = Q4_SLOT_PLE_NORM_QUERY;
    else if (strcmp(suffix, "nextn.eh_proj.weight") == 0)       t->slot = Q4_SLOT_NEXTN_EH_PROJ;
    else if (strcmp(suffix, "nextn.enorm.weight") == 0)         t->slot = Q4_SLOT_NEXTN_ENORM;
    else if (strcmp(suffix, "nextn.hnorm.weight") == 0)         t->slot = Q4_SLOT_NEXTN_HNORM;
    else if (strcmp(suffix, "nextn.hc_head_norm.weight") == 0)  t->slot = Q4_SLOT_NEXTN_HC_HEAD_NORM;
    else if (strcmp(suffix, "nextn.hc_head_down.weight") == 0)  t->slot = Q4_SLOT_NEXTN_HC_HEAD_DOWN;
    else if (strcmp(suffix, "nextn.hc_head_up.weight") == 0)    t->slot = Q4_SLOT_NEXTN_HC_HEAD_UP;
    else {
        fprintf(stderr, "Unrecognized layer tensor: %s\n", t->name);
        exit(1);
    }
}

/* Read string array from GGUF directly into a packed pool + uint32 offsets */
static void gr_read_str_array(GgufReader *r, uint32_t expected_n,
                              uint32_t **out_offsets, char **out_pool, uint64_t *out_pool_bytes) {
    uint32_t et = gr_u32(r);
    uint64_t n  = gr_u64(r);
    if (et != 8 || n != expected_n) {
        fprintf(stderr, "String array mismatch: et=%u n=%llu expected=%u\n",
                et, (unsigned long long)n, expected_n);
        exit(1);
    }
    uint32_t *offs = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
    size_t cap = 8ULL << 20;
    size_t used = 0;
    char *pool = (char *)malloc(cap);
    if (!offs || !pool) die("oom str array");

    for (uint64_t i = 0; i < n; i++) {
        uint64_t len = gr_u64(r);
        if (used + len > cap) {
            while (used + len > cap) cap *= 2;
            pool = (char *)realloc(pool, cap);
            if (!pool) die("oom realloc str pool");
        }
        offs[i] = (uint32_t)used;
        if (len > 0) gr_read(r, pool + used, len);
        used += len;
    }
    offs[n] = (uint32_t)used;
    *out_offsets = offs;
    *out_pool = pool;
    *out_pool_bytes = used;
}

/* Index Shard 2 PLE table IN-PLACE (zero duplication!) */
static void index_shard2_ple(const char *shard2_path, Q4FixedHeader *hdr) {
    FILE *fp = fopen(shard2_path, "rb");
    if (!fp) die("open shard2");
    GgufReader r = { fp };

    char magic[4];
    gr_read(&r, magic, 4);
    if (memcmp(magic, "GGUF", 4) != 0) die("shard2 bad GGUF magic");
    uint32_t ver = gr_u32(&r);
    uint64_t nt  = gr_u64(&r);
    uint64_t nkv = gr_u64(&r);
    if (ver != 3 || nt != 1) {
        fprintf(stderr, "Unexpected shard2 ver=%u nt=%llu\n", ver, (unsigned long long)nt);
        exit(1);
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        char *k = gr_str_alloc(&r, NULL);
        uint32_t vt = gr_u32(&r);
        if (strcmp(k, "general.alignment") == 0 && vt == 4) {
            alignment = gr_u32(&r);
        } else {
            gr_skip_val(&r, vt);
        }
        free(k);
    }

    char *tname = gr_str_alloc(&r, NULL);
    uint32_t nd = gr_u32(&r);
    uint64_t dims[4] = {1, 1, 1, 1};
    for (uint32_t d = 0; d < nd; d++) dims[d] = gr_u64(&r);
    uint32_t ttype = gr_u32(&r);
    uint64_t rel_off = gr_u64(&r);
    int64_t hdr_end = ftello(fp);
    uint64_t data_off = q4_align_up((uint64_t)hdr_end, alignment) + rel_off;

    if (strcmp(tname, "per_layer_token_embd.weight") != 0 || ttype != Q4_TYPE_IQ4_NL ||
        nd != 2 || dims[0] != Q4_PLE_DIM) {
        fprintf(stderr, "Unexpected PLE tensor in shard2: %s type=%u dims=[%llu,%llu]\n",
                tname, ttype, (unsigned long long)dims[0], (unsigned long long)dims[1]);
        exit(1);
    }

    uint32_t bs, ts;
    q4_type_block_info(ttype, &bs, &ts);
    uint64_t nbytes = (dims[0] * dims[1] / bs) * ts;

    struct stat st;
    if (fstat(fileno(fp), &st) != 0) die("fstat shard2");
    if ((uint64_t)st.st_size < data_off + nbytes) die("shard2 truncated");

    hdr->ple_shard2_data_offset = data_off;
    hdr->ple_shard2_nbytes      = nbytes;
    hdr->ple_shard2_rows        = dims[1];
    size_t s2_len = strlen(shard2_path);
    if (s2_len >= sizeof(hdr->ple_shard2_path)) die("shard2 path too long (>=256 bytes)");
    memcpy(hdr->ple_shard2_path, shard2_path, s2_len + 1);

    printf("[Shard 2 PLE] Indexed IN-PLACE (0 B duplicated): %s\n", shard2_path);
    printf("              tensor=%s type=%s dims=[%llu, %llu] data_off=%llu size=%.2f MiB\n",
           tname, q4_type_name(ttype), (unsigned long long)dims[0], (unsigned long long)dims[1],
           (unsigned long long)data_off, (double)nbytes / (1024.0 * 1024.0));

    free(tname);
    fclose(fp);
}

int main(int argc, char **argv) {
    const char *home = getenv("HOME");
    char def_s1[1024], def_s2[1024], def_out[1024];
    snprintf(def_s1,  sizeof(def_s1),  "%s/Downloads/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", (home && home[0]) ? home : ".");
    snprintf(def_s2,  sizeof(def_s2),  "%s/Downloads/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf", (home && home[0]) ? home : ".");
    snprintf(def_out, sizeof(def_out), "%s/models/qwen4", (home && home[0]) ? home : ".");
    const char *shard1_path = def_s1;
    const char *shard2_path = def_s2;
    const char *out_dir     = def_out;

    if (argc >= 4) {
        shard1_path = argv[1];
        shard2_path = argv[2];
        out_dir     = argv[3];
    }

    double t_start = now_sec();
    Q4FixedHeader fhdr;
    memset(&fhdr, 0, sizeof(fhdr));
    fhdr.magic        = Q4_FIXED_MAGIC;
    fhdr.version      = Q4_FORMAT_VERSION;
    fhdr.n_layers     = Q4_N_LAYERS;
    fhdr.n_layers_all = Q4_N_LAYERS_ALL;
    fhdr.vocab_size   = Q4_VOCAB_SIZE;
    fhdr.n_merges     = Q4_N_MERGES;
    fhdr.ple_n_heads  = Q4_PLE_N_HEADS;

    /* 1. Index Shard 2 PLE in-place */
    index_shard2_ple(shard2_path, &fhdr);

    /* 2. Parse Shard 1 GGUF header, metadata, tokenizer, and tensor table */
    FILE *fp1 = fopen(shard1_path, "rb");
    if (!fp1) die("open shard1");
    GgufReader r1 = { fp1 };

    char magic[4];
    gr_read(&r1, magic, 4);
    if (memcmp(magic, "GGUF", 4) != 0) die("shard1 bad GGUF magic");
    uint32_t ver = gr_u32(&r1);
    uint64_t nt  = gr_u64(&r1);
    uint64_t nkv = gr_u64(&r1);
    if (ver != 3) die("shard1 expected GGUF v3");
    printf("[Shard 1] Parsing GGUF v3: %llu tensors, %llu KVs...\n",
           (unsigned long long)nt, (unsigned long long)nkv);

    uint64_t alignment = 32;
    uint32_t *tok_offs = NULL, *merge_offs = NULL;
    int32_t  *tok_types = NULL;
    char     *tok_pool = NULL, *merge_pool = NULL;
    uint64_t  tok_pool_bytes = 0, merge_pool_bytes = 0;
    float    *hdmd_signs_f32 = NULL;
    uint32_t  hdmd_signs_len = 0;

    for (uint64_t i = 0; i < nkv; i++) {
        char *k = gr_str_alloc(&r1, NULL);
        uint32_t vt = gr_u32(&r1);

        if (strcmp(k, "general.alignment") == 0 && vt == 4) {
            alignment = gr_u32(&r1);
        } else if (strcmp(k, "tokenizer.ggml.eos_token_id") == 0 && vt == 4) {
            fhdr.eos_token_id = gr_u32(&r1);
        } else if (strcmp(k, "tokenizer.ggml.padding_token_id") == 0 && vt == 4) {
            fhdr.pad_token_id = gr_u32(&r1);
        } else if (strcmp(k, "qwen4exp.ple.eos_token_id") == 0 && vt == 4) {
            fhdr.ple_eos_token_id = gr_u32(&r1);
        } else if (strcmp(k, "qwen4exp.ple.image_token_id") == 0 && vt == 4) {
            fhdr.ple_image_token_id = gr_u32(&r1);
        } else if (strcmp(k, "qwen4exp.ple.layer_multipliers") == 0 && vt == 9) {
            uint32_t et = gr_u32(&r1);
            uint64_t n  = gr_u64(&r1);
            if (et != 10 || n != Q4_PLE_NGRAM_SIZE) die("bad ple_multipliers");
            for (uint64_t j = 0; j < n; j++) fhdr.ple_multipliers[j] = gr_u64(&r1);
        } else if (strcmp(k, "qwen4exp.ple.head_offsets") == 0 && vt == 9) {
            uint32_t et = gr_u32(&r1);
            uint64_t n  = gr_u64(&r1);
            if (et != 10 || n != Q4_PLE_N_HEADS) die("bad ple_head_offsets");
            for (uint64_t j = 0; j < n; j++) fhdr.ple_head_offsets[j] = (uint32_t)gr_u64(&r1);
        } else if (strcmp(k, "qwen4exp.ple.head_vocab_sizes") == 0 && vt == 9) {
            uint32_t et = gr_u32(&r1);
            uint64_t n  = gr_u64(&r1);
            if (et != 10 || n != Q4_PLE_N_HEADS) die("bad ple_head_vocab_sizes");
            for (uint64_t j = 0; j < n; j++) fhdr.ple_head_vocab_sizes[j] = (uint32_t)gr_u64(&r1);
        } else if (strcmp(k, "tokenizer.ggml.tokens") == 0 && vt == 9) {
            gr_read_str_array(&r1, Q4_VOCAB_SIZE, &tok_offs, &tok_pool, &tok_pool_bytes);
        } else if (strcmp(k, "tokenizer.ggml.merges") == 0 && vt == 9) {
            gr_read_str_array(&r1, Q4_N_MERGES, &merge_offs, &merge_pool, &merge_pool_bytes);
        } else if (strcmp(k, "tokenizer.ggml.token_type") == 0 && vt == 9) {
            uint32_t et = gr_u32(&r1);
            uint64_t n  = gr_u64(&r1);
            if (et != 5 || n != Q4_VOCAB_SIZE) die("bad token_type");
            tok_types = (int32_t *)malloc(n * sizeof(int32_t));
            if (!tok_types) die("oom tok_types");
            for (uint64_t j = 0; j < n; j++) tok_types[j] = gr_i32(&r1);
        } else if (strcmp(k, "prism.hadamard.sign_values") == 0 && vt == 9) {
            uint32_t et = gr_u32(&r1);
            uint64_t n  = gr_u64(&r1);
            if (et != 5 || n != 6912ULL) die("bad prism.hadamard.sign_values");
            hdmd_signs_f32 = (float *)malloc(n * sizeof(float));
            if (!hdmd_signs_f32) die("oom hdmd_signs");
            for (uint64_t j = 0; j < n; j++) {
                int32_t sv = gr_i32(&r1);
                if (sv != 1 && sv != -1) die("prism.hadamard.sign_values must be +/-1");
                hdmd_signs_f32[j] = (float)sv;
            }
            hdmd_signs_len = (uint32_t)n;
            printf("[Hadamard] Loaded prism.hadamard.sign_values (%u floats = [256|512|2048|4096])\n", hdmd_signs_len);
        } else {
            gr_skip_val(&r1, vt);
        }
        free(k);
    }

    if (!tok_offs || !merge_offs || !tok_types) die("missing tokenizer metadata in shard1");

    GgufTensor *tensors = (GgufTensor *)calloc(nt + 2, sizeof(GgufTensor));
    if (!tensors) die("oom tensors");

    for (uint64_t i = 0; i < nt; i++) {
        char *tname = gr_str_alloc(&r1, NULL);
        snprintf(tensors[i].name, sizeof(tensors[i].name), "%s", tname);
        free(tname);
        tensors[i].n_dims = gr_u32(&r1);
        if (tensors[i].n_dims > 4) die("n_dims > 4");
        uint64_t ne = 1;
        for (uint32_t d = 0; d < 4; d++) tensors[i].dims[d] = 1;
        for (uint32_t d = 0; d < tensors[i].n_dims; d++) {
            tensors[i].dims[d] = gr_u64(&r1);
            ne *= tensors[i].dims[d];
        }
        tensors[i].ggml_type  = gr_u32(&r1);
        tensors[i].rel_offset = gr_u64(&r1);
        uint32_t bs, ts;
        q4_type_block_info(tensors[i].ggml_type, &bs, &ts);
        if (bs == 0 || (ne % bs) != 0) {
            fprintf(stderr, "Unsupported type %u for %s\n", tensors[i].ggml_type, tensors[i].name);
            exit(1);
        }
        tensors[i].nbytes = (ne / bs) * ts;
        classify_tensor(&tensors[i]);
    }

    uint64_t hdr_end  = (uint64_t)ftello(fp1);
    uint64_t data_off = q4_align_up(hdr_end, alignment);
    for (uint64_t i = 0; i < nt; i++) {
        tensors[i].abs_offset = data_off + tensors[i].rel_offset;
    }
    fclose(fp1);

    /* Open Shard 1 for pread (needed before writing fixed/experts for perm inversion & BF16->F16) */
    int fd_s1 = open(shard1_path, O_RDONLY);
    if (fd_s1 < 0) die("open shard1 fd");

    /* Optional synthetic tensor for prism.hadamard signs */
    if (hdmd_signs_f32) {
        GgufTensor *ht = &tensors[nt++];
        snprintf(ht->name, sizeof(ht->name), "prism.hadamard.signs");
        ht->n_dims     = 1;
        ht->dims[0]    = hdmd_signs_len;
        ht->dims[1]    = ht->dims[2] = ht->dims[3] = 1;
        ht->ggml_type  = Q4_TYPE_F32;
        ht->nbytes     = (uint64_t)hdmd_signs_len * sizeof(float);
        ht->layer      = -1;
        ht->slot       = Q4_SLOT_HDMD_SIGNS;
        ht->exp_kind   = 0;
        ht->synth_data = hdmd_signs_f32;
    }

    /* Separate fixed tensors vs MoE expert tensors (+ TernaryNet mixed stacks & maps) */
    GgufTensor *exp_gate[Q4_N_LAYERS_ALL]    = {0};
    GgufTensor *exp_up[Q4_N_LAYERS_ALL]      = {0};
    GgufTensor *exp_down[Q4_N_LAYERS_ALL]    = {0};
    GgufTensor *exp_gate_hi[Q4_N_LAYERS_ALL] = {0};
    GgufTensor *exp_up_hi[Q4_N_LAYERS_ALL]   = {0};
    GgufTensor *exp_down_hi[Q4_N_LAYERS_ALL] = {0};
    GgufTensor *gu_map_lo[Q4_N_LAYERS_ALL]   = {0};
    GgufTensor *gu_map_hi[Q4_N_LAYERS_ALL]   = {0};
    GgufTensor *dn_map_lo[Q4_N_LAYERS_ALL]   = {0};
    GgufTensor *dn_map_hi[Q4_N_LAYERS_ALL]   = {0};
    bool has_tiered_experts = false;

    GgufTensor **fixed_main = (GgufTensor **)malloc(nt * sizeof(GgufTensor *));
    GgufTensor **fixed_mtp  = (GgufTensor **)malloc(nt * sizeof(GgufTensor *));
    GgufTensor *tok_embd_t  = NULL;
    uint32_t n_main = 0, n_mtp = 0, n_exp_tensors = 0;

    for (uint64_t i = 0; i < nt; i++) {
        GgufTensor *t = &tensors[i];
        if (t->exp_kind != 0) {
            switch (t->exp_kind) {
                case 1:  exp_gate[t->layer]    = t; break;
                case 2:  exp_up[t->layer]      = t; break;
                case 3:  exp_down[t->layer]    = t; break;
                case 4:  exp_gate_hi[t->layer] = t; has_tiered_experts = true; break;
                case 5:  exp_up_hi[t->layer]   = t; has_tiered_experts = true; break;
                case 6:  exp_down_hi[t->layer] = t; has_tiered_experts = true; break;
                case 7:  gu_map_lo[t->layer]   = t; break;
                case 8:  gu_map_hi[t->layer]   = t; break;
                case 9:  dn_map_lo[t->layer]   = t; break;
                case 10: dn_map_hi[t->layer]   = t; break;
            }
            n_exp_tensors++;
        } else if (t->layer == Q4_N_LAYERS) {
            fixed_mtp[n_mtp++] = t;
        } else if (t->slot == Q4_SLOT_TOKEN_EMBD) {
            tok_embd_t = t;
        } else {
            /* Pre-transform special tensors at pack time */
            if (t->slot == Q4_SLOT_OUTPUT_FWD_PERM) {
                if (t->ggml_type != Q4_TYPE_I32 || t->nbytes != (uint64_t)Q4_VOCAB_SIZE * sizeof(int32_t)) {
                    die("bad output_inv_perm shape/type");
                }
                int32_t *inv = (int32_t *)malloc((size_t)t->nbytes);
                int32_t *fwd = (int32_t *)malloc((size_t)t->nbytes);
                if (!inv || !fwd) die("oom output_fwd_perm");
                pread_exact(fd_s1, inv, (size_t)t->nbytes, t->abs_offset);
                for (int j = 0; j < Q4_VOCAB_SIZE; j++) fwd[j] = -1;
                for (int v = 0; v < Q4_VOCAB_SIZE; v++) {
                    int32_t p = inv[v];
                    if (p < 0 || p >= Q4_VOCAB_SIZE || fwd[p] != -1) die("output_inv_perm is not a bijection");
                    fwd[p] = v;
                }
                free(inv);
                t->synth_data = fwd;
                printf("[SplitHead] Inverted output_inv_perm -> output_fwd_perm (%d vocab rows verified bijection)\n", Q4_VOCAB_SIZE);
            } else if (t->slot == Q4_SLOT_PLE_CONV1D && t->ggml_type == Q4_TYPE_BF16) {
                /* Convert BF16 -> F16 at pack time so ple_dilated_conv_add_kernel stays 100% unified! */
                size_t ne = (size_t)(t->nbytes / 2);
                uint16_t *src_bf = (uint16_t *)malloc(ne * 2);
                uint16_t *dst_fp = (uint16_t *)malloc(ne * 2);
                if (!src_bf || !dst_fp) die("oom ple_conv1d bf16->f16");
                pread_exact(fd_s1, src_bf, ne * 2, t->abs_offset);
                for (size_t j = 0; j < ne; j++) {
                    uint32_t u = ((uint32_t)src_bf[j]) << 16;
                    float f;
                    memcpy(&f, &u, 4);
                    dst_fp[j] = f32_to_f16_bits(f);
                }
                free(src_bf);
                t->ggml_type  = Q4_TYPE_F16;
                t->synth_data = dst_fp;
                printf("[PLE] Converted blk.1.ple_conv1d.weight BF16 -> F16 (%zu elems)\n", ne);
            }
            fixed_main[n_main++] = t;
        }
    }
    if (!tok_embd_t) die("token_embd.weight not found");
    /* Put token_embd at the very end of fixed_main (4KB-aligned) so streaming it is optional */
    fixed_main[n_main++] = tok_embd_t;

    for (int l = 0; l < Q4_N_LAYERS_ALL; l++) {
        if (!exp_gate[l] || !exp_up[l] || !exp_down[l]) {
            fprintf(stderr, "Missing expert tensor in layer %d\n", l);
            exit(1);
        }
    }
    uint32_t n_fixed = n_main + n_mtp;
    printf("[Classify] Fixed tensors: %u (%u main + %u MTP) | Expert/map tensors: %u (%s)\n",
           n_fixed, n_main, n_mtp, n_exp_tensors,
           has_tiered_experts ? "v2 mixed-tier T3_2+P5_1" : "v1 uniform");

    /* ========================================================================
     * 3. Write qwen4_fixed.bin
     * ======================================================================== */
    char fixed_path[2048], experts_path[2048];
    snprintf(fixed_path, sizeof(fixed_path), "%s/qwen4_fixed.bin", out_dir);
    snprintf(experts_path, sizeof(experts_path), "%s/qwen4_experts.bin", out_dir);

    Q4TensorDesc *dir = (Q4TensorDesc *)calloc(n_fixed, sizeof(Q4TensorDesc));
    if (!dir) die("oom dir");

    /* Assign slab offsets for Section 2 (main GPU slab) and Section 3 (MTP GPU slab) */
    uint64_t cur_main = 0;
    for (uint32_t i = 0; i < n_main; i++) {
        GgufTensor *t = fixed_main[i];
        if (t->slot == Q4_SLOT_TOKEN_EMBD) {
            cur_main = q4_align_up(cur_main, Q4_PAGE_SIZE);
            fhdr.gpu_main_no_embd_bytes = cur_main;
            fhdr.tok_embd_slab_offset   = cur_main;
            fhdr.tok_embd_nbytes        = t->nbytes;
        } else {
            cur_main = q4_align_up(cur_main, Q4_TENSOR_ALIGN);
        }
        Q4TensorDesc *d = &dir[i];
        snprintf(d->name, sizeof(d->name), "%s", t->name);
        d->layer       = t->layer;
        d->slot        = (uint16_t)t->slot;
        d->ggml_type   = (uint16_t)t->ggml_type;
        d->n_dims      = t->n_dims;
        d->section     = 0;
        memcpy(d->dims, t->dims, sizeof(d->dims));
        d->nbytes      = t->nbytes;
        d->slab_offset = cur_main;
        cur_main += t->nbytes;
    }
    uint64_t gpu_main_bytes = q4_align_up(cur_main, Q4_PAGE_SIZE);

    uint64_t cur_mtp = 0;
    for (uint32_t i = 0; i < n_mtp; i++) {
        GgufTensor *t = fixed_mtp[i];
        cur_mtp = q4_align_up(cur_mtp, Q4_TENSOR_ALIGN);
        Q4TensorDesc *d = &dir[n_main + i];
        snprintf(d->name, sizeof(d->name), "%s", t->name);
        d->layer       = t->layer;
        d->slot        = (uint16_t)t->slot;
        d->ggml_type   = (uint16_t)t->ggml_type;
        d->n_dims      = t->n_dims;
        d->section     = 1;
        memcpy(d->dims, t->dims, sizeof(d->dims));
        d->nbytes      = t->nbytes;
        d->slab_offset = cur_mtp;
        cur_mtp += t->nbytes;
    }
    uint64_t gpu_mtp_bytes = q4_align_up(cur_mtp, Q4_PAGE_SIZE);

    /* Compute section file offsets in qwen4_fixed.bin (all 4KB-aligned) */
    uint64_t tok_blob_bytes =
        2 * sizeof(uint32_t) +
        (uint64_t)(Q4_VOCAB_SIZE + 1) * sizeof(uint32_t) +
        (uint64_t)Q4_VOCAB_SIZE * sizeof(int32_t) +
        (uint64_t)(Q4_N_MERGES + 1) * sizeof(uint32_t) +
        2 * sizeof(uint64_t) +
        tok_pool_bytes + merge_pool_bytes;

    fhdr.n_fixed_tensors = n_fixed;
    fhdr.dir_offset      = Q4_PAGE_SIZE;
    fhdr.dir_bytes       = (uint64_t)n_fixed * sizeof(Q4TensorDesc);
    fhdr.tok_offset      = q4_align_up(fhdr.dir_offset + fhdr.dir_bytes, Q4_PAGE_SIZE);
    fhdr.tok_bytes       = tok_blob_bytes;
    fhdr.gpu_main_offset = q4_align_up(fhdr.tok_offset + fhdr.tok_bytes, Q4_PAGE_SIZE);
    fhdr.gpu_main_bytes  = gpu_main_bytes;
    fhdr.gpu_mtp_offset  = q4_align_up(fhdr.gpu_main_offset + fhdr.gpu_main_bytes, Q4_PAGE_SIZE);
    fhdr.gpu_mtp_bytes   = gpu_mtp_bytes;

    int fd_fix = open(fixed_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd_fix < 0) die("create qwen4_fixed.bin");

    /* Write placeholder header & directory */
    write_zeros(fd_fix, (size_t)fhdr.tok_offset);

    /* Write Section 1: Tokenizer blob */
    uint32_t tok_hdr[2] = { Q4_VOCAB_SIZE, Q4_N_MERGES };
    write_exact(fd_fix, tok_hdr, sizeof(tok_hdr));
    write_exact(fd_fix, tok_offs,  (size_t)(Q4_VOCAB_SIZE + 1) * sizeof(uint32_t));
    write_exact(fd_fix, tok_types, (size_t)Q4_VOCAB_SIZE * sizeof(int32_t));
    write_exact(fd_fix, merge_offs,(size_t)(Q4_N_MERGES + 1) * sizeof(uint32_t));
    uint64_t pool_lens[2] = { tok_pool_bytes, merge_pool_bytes };
    write_exact(fd_fix, pool_lens, sizeof(pool_lens));
    write_exact(fd_fix, tok_pool,  (size_t)tok_pool_bytes);
    write_exact(fd_fix, merge_pool,(size_t)merge_pool_bytes);
    uint64_t cur_file_pos = fhdr.tok_offset + tok_blob_bytes;
    if (cur_file_pos < fhdr.gpu_main_offset) {
        write_zeros(fd_fix, (size_t)(fhdr.gpu_main_offset - cur_file_pos));
    }

    free(tok_offs); free(tok_types); free(merge_offs); free(tok_pool); free(merge_pool);

    /* Write Section 2 (main GPU slab) and Section 3 (MTP GPU slab) with FNV-1a hashing */
    printf("[Fixed] Writing %s (main=%.2f MiB, mtp=%.2f MiB, tok=%.2f MiB)...\n",
           fixed_path,
           (double)fhdr.gpu_main_bytes / (1024.0 * 1024.0),
           (double)fhdr.gpu_mtp_bytes  / (1024.0 * 1024.0),
           (double)fhdr.tok_bytes      / (1024.0 * 1024.0));
    fflush(stdout);

    size_t io_buf_sz = 32ULL << 20;
    uint8_t *io_buf = (uint8_t *)malloc(io_buf_sz);
    if (!io_buf) die("oom io_buf");

    double t_fix0 = now_sec();
    /* Section 2 */
    uint64_t slab_pos = 0;
    for (uint32_t i = 0; i < n_main; i++) {
        GgufTensor *t = fixed_main[i];
        Q4TensorDesc *d = &dir[i];
        if (d->slab_offset > slab_pos) {
            write_zeros(fd_fix, (size_t)(d->slab_offset - slab_pos));
            slab_pos = d->slab_offset;
        }
        uint64_t h = 14695981039346656037ULL;
        if (t->synth_data) {
            h = q4_fnv1a_update(h, t->synth_data, (size_t)t->nbytes);
            write_exact(fd_fix, t->synth_data, (size_t)t->nbytes);
            free(t->synth_data);
            t->synth_data = NULL;
        } else {
            uint64_t rem = t->nbytes;
            uint64_t src_off = t->abs_offset;
            while (rem > 0) {
                size_t chunk = rem > io_buf_sz ? io_buf_sz : (size_t)rem;
                pread_exact(fd_s1, io_buf, chunk, src_off);
                h = q4_fnv1a_update(h, io_buf, chunk);
                write_exact(fd_fix, io_buf, chunk);
                src_off += chunk;
                rem -= chunk;
            }
        }
        d->fnv1a_hash = h;
        slab_pos += t->nbytes;
    }
    if (slab_pos < fhdr.gpu_main_bytes) {
        write_zeros(fd_fix, (size_t)(fhdr.gpu_main_bytes - slab_pos));
    }

    /* Section 3 (MTP L40 fixed) */
    slab_pos = 0;
    for (uint32_t i = 0; i < n_mtp; i++) {
        GgufTensor *t = fixed_mtp[i];
        Q4TensorDesc *d = &dir[n_main + i];
        if (d->slab_offset > slab_pos) {
            write_zeros(fd_fix, (size_t)(d->slab_offset - slab_pos));
            slab_pos = d->slab_offset;
        }
        uint64_t h = 14695981039346656037ULL;
        if (t->synth_data) {
            h = q4_fnv1a_update(h, t->synth_data, (size_t)t->nbytes);
            write_exact(fd_fix, t->synth_data, (size_t)t->nbytes);
            free(t->synth_data);
            t->synth_data = NULL;
        } else {
            uint64_t rem = t->nbytes;
            uint64_t src_off = t->abs_offset;
            while (rem > 0) {
                size_t chunk = rem > io_buf_sz ? io_buf_sz : (size_t)rem;
                pread_exact(fd_s1, io_buf, chunk, src_off);
                h = q4_fnv1a_update(h, io_buf, chunk);
                write_exact(fd_fix, io_buf, chunk);
                src_off += chunk;
                rem -= chunk;
            }
        }
        d->fnv1a_hash = h;
        slab_pos += t->nbytes;
    }
    if (slab_pos < fhdr.gpu_mtp_bytes) {
        write_zeros(fd_fix, (size_t)(fhdr.gpu_mtp_bytes - slab_pos));
    }

    /* Finalize header and tensor directory at start of qwen4_fixed.bin */
    pwrite_exact(fd_fix, &fhdr, sizeof(fhdr), 0);
    pwrite_exact(fd_fix, dir, (size_t)fhdr.dir_bytes, fhdr.dir_offset);
    fsync(fd_fix);
    close(fd_fix);
    double t_fix_dt = now_sec() - t_fix0;
    printf("[Fixed] Done in %.2fs (%.1f MB/s)\n",
           t_fix_dt, (double)(fhdr.gpu_main_bytes + fhdr.gpu_mtp_bytes) / t_fix_dt / 1e6);

    free(io_buf);
    free(dir);
    free(fixed_main);
    free(fixed_mtp);

    /* ========================================================================
     * 4. Write qwen4_experts.bin (v1 uniform OR v2 mixed-tier per-expert table)
     * ======================================================================== */
    printf("[Experts] Packing 41 layers x 256 experts (%s) -> %s...\n",
           has_tiered_experts ? "v2 mixed-tier" : "v1 uniform", experts_path);
    fflush(stdout);
    double t_exp0 = now_sec();

    Q4ExpertsHeader ehdr;
    memset(&ehdr, 0, sizeof(ehdr));
    ehdr.magic        = Q4_EXPERTS_MAGIC;
    ehdr.version      = has_tiered_experts ? Q4_EXPERTS_VERSION_V2 : Q4_FORMAT_VERSION;
    ehdr.n_layers_all = Q4_N_LAYERS_ALL;
    ehdr.n_experts    = Q4_N_EXPERTS;

    const size_t total_exps = (size_t)Q4_N_LAYERS_ALL * Q4_N_EXPERTS;
    Q4ExpertRec *exp_recs = NULL;
    uint64_t exp_file_pos = Q4_PAGE_SIZE;

    int fd_exp = open(experts_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd_exp < 0) die("create qwen4_experts.bin");

    if (has_tiered_experts) {
        exp_recs = (Q4ExpertRec *)calloc(total_exps, sizeof(Q4ExpertRec));
        if (!exp_recs) die("oom exp_recs");
        ehdr.exp_dir_offset = Q4_PAGE_SIZE;
        ehdr.exp_dir_bytes  = (uint64_t)total_exps * sizeof(Q4ExpertRec);
        exp_file_pos        = q4_align_up(ehdr.exp_dir_offset + ehdr.exp_dir_bytes, Q4_PAGE_SIZE);
    }
    /* Write placeholder header (+ placeholder v2 directory) */
    write_zeros(fd_exp, (size_t)exp_file_pos);

    size_t wbuf_cap = 32ULL << 20;
    uint8_t *wbuf   = (uint8_t *)malloc(wbuf_cap);
    if (!wbuf) die("oom wbuf");

    uint32_t max_main_exp = 0, max_mtp_exp = 0;

    for (int l = 0; l < Q4_N_LAYERS_ALL; l++) {
        GgufTensor *tg = exp_gate[l], *tu = exp_up[l], *td = exp_down[l];
        GgufTensor *tg_hi = exp_gate_hi[l], *tu_hi = exp_up_hi[l], *td_hi = exp_down_hi[l];

        uint64_t n_gu_lo = tg->dims[2], n_gu_hi = tg_hi ? tg_hi->dims[2] : 0;
        uint64_t n_dn_lo = td->dims[2], n_dn_hi = td_hi ? td_hi->dims[2] : 0;
        if (n_gu_lo + n_gu_hi != Q4_N_EXPERTS || n_dn_lo + n_dn_hi != Q4_N_EXPERTS) {
            fprintf(stderr, "Layer %d expert count mismatch: gu=%llu+%llu dn=%llu+%llu\n",
                    l, (unsigned long long)n_gu_lo, (unsigned long long)n_gu_hi,
                    (unsigned long long)n_dn_lo, (unsigned long long)n_dn_hi);
            exit(1);
        }

        uint32_t g_lo_sz = (uint32_t)(tg->nbytes / n_gu_lo);
        uint32_t u_lo_sz = (uint32_t)(tu->nbytes / n_gu_lo);
        uint32_t d_lo_sz = (uint32_t)(td->nbytes / n_dn_lo);
        uint32_t g_hi_sz = tg_hi ? (uint32_t)(tg_hi->nbytes / n_gu_hi) : 0;
        uint32_t u_hi_sz = tu_hi ? (uint32_t)(tu_hi->nbytes / n_gu_hi) : 0;
        uint32_t d_hi_sz = td_hi ? (uint32_t)(td_hi->nbytes / n_dn_hi) : 0;

        uint8_t *buf_g    = (uint8_t *)malloc((size_t)tg->nbytes);
        uint8_t *buf_u    = (uint8_t *)malloc((size_t)tu->nbytes);
        uint8_t *buf_d    = (uint8_t *)malloc((size_t)td->nbytes);
        uint8_t *buf_g_hi = tg_hi ? (uint8_t *)malloc((size_t)tg_hi->nbytes) : NULL;
        uint8_t *buf_u_hi = tu_hi ? (uint8_t *)malloc((size_t)tu_hi->nbytes) : NULL;
        uint8_t *buf_d_hi = td_hi ? (uint8_t *)malloc((size_t)td_hi->nbytes) : NULL;
        if (!buf_g || !buf_u || !buf_d || (tg_hi && !buf_g_hi) || (tu_hi && !buf_u_hi) || (td_hi && !buf_d_hi)) {
            die("oom layer expert read buffers");
        }

        pread_exact(fd_s1, buf_g, (size_t)tg->nbytes, tg->abs_offset);
        pread_exact(fd_s1, buf_u, (size_t)tu->nbytes, tu->abs_offset);
        pread_exact(fd_s1, buf_d, (size_t)td->nbytes, td->abs_offset);
        if (tg_hi) pread_exact(fd_s1, buf_g_hi, (size_t)tg_hi->nbytes, tg_hi->abs_offset);
        if (tu_hi) pread_exact(fd_s1, buf_u_hi, (size_t)tu_hi->nbytes, tu_hi->abs_offset);
        if (td_hi) pread_exact(fd_s1, buf_d_hi, (size_t)td_hi->nbytes, td_hi->abs_offset);

        float gu_mlo[Q4_N_EXPERTS], gu_mhi[Q4_N_EXPERTS];
        float dn_mlo[Q4_N_EXPERTS], dn_mhi[Q4_N_EXPERTS];
        if (tg_hi) {
            if (!gu_map_lo[l] || !gu_map_hi[l]) die("missing gu_map_lo/hi");
            pread_exact(fd_s1, gu_mlo, sizeof(gu_mlo), gu_map_lo[l]->abs_offset);
            pread_exact(fd_s1, gu_mhi, sizeof(gu_mhi), gu_map_hi[l]->abs_offset);
        }
        if (td_hi) {
            if (!dn_map_lo[l] || !dn_map_hi[l]) die("missing dn_map_lo/hi");
            pread_exact(fd_s1, dn_mlo, sizeof(dn_mlo), dn_map_lo[l]->abs_offset);
            pread_exact(fd_s1, dn_mhi, sizeof(dn_mhi), dn_map_hi[l]->abs_offset);
        }

        Q4ExpertLayerDesc *ld = &ehdr.layers[l];
        ld->layer_file_offset   = exp_file_pos;
        ld->expert_stride_bytes = g_lo_sz + u_lo_sz + d_lo_sz;
        ld->gate_bytes          = g_lo_sz;
        ld->up_bytes            = u_lo_sz;
        ld->down_bytes          = d_lo_sz;
        ld->gate_off            = 0;
        ld->up_off              = g_lo_sz;
        ld->down_off            = g_lo_sz + u_lo_sz;
        ld->gate_type           = (uint16_t)tg->ggml_type;
        ld->up_type             = (uint16_t)tu->ggml_type;
        ld->down_type           = (uint16_t)td->ggml_type;

        size_t wused = 0;
        uint32_t layer_min_stride = 0xFFFFFFFFU, layer_max_stride = 0;

        for (uint32_t e = 0; e < Q4_N_EXPERTS; e++) {
            const uint8_t *pg, *pu, *pd;
            uint32_t g_sz, u_sz, d_sz;
            uint16_t g_tp, u_tp, d_tp;

            if (tg_hi) {
                int ilo = (int)gu_mlo[e];
                int ihi = (int)gu_mhi[e];
                if (ihi >= 0 && ilo < 0) {
                    if ((uint64_t)ihi >= n_gu_hi) die("gu_map_hi out of bounds");
                    pg = buf_g_hi + (size_t)ihi * g_hi_sz; g_sz = g_hi_sz; g_tp = (uint16_t)tg_hi->ggml_type;
                    pu = buf_u_hi + (size_t)ihi * u_hi_sz; u_sz = u_hi_sz; u_tp = (uint16_t)tu_hi->ggml_type;
                } else if (ilo >= 0 && ihi < 0) {
                    if ((uint64_t)ilo >= n_gu_lo) die("gu_map_lo out of bounds");
                    pg = buf_g + (size_t)ilo * g_lo_sz; g_sz = g_lo_sz; g_tp = (uint16_t)tg->ggml_type;
                    pu = buf_u + (size_t)ilo * u_lo_sz; u_sz = u_lo_sz; u_tp = (uint16_t)tu->ggml_type;
                } else {
                    fprintf(stderr, "Layer %d exp %u ambiguous gu_map: lo=%d hi=%d\n", l, e, ilo, ihi);
                    exit(1);
                }
            } else {
                pg = buf_g + (size_t)e * g_lo_sz; g_sz = g_lo_sz; g_tp = (uint16_t)tg->ggml_type;
                pu = buf_u + (size_t)e * u_lo_sz; u_sz = u_lo_sz; u_tp = (uint16_t)tu->ggml_type;
            }

            if (td_hi) {
                int ilo = (int)dn_mlo[e];
                int ihi = (int)dn_mhi[e];
                if (ihi >= 0 && ilo < 0) {
                    if ((uint64_t)ihi >= n_dn_hi) die("dn_map_hi out of bounds");
                    pd = buf_d_hi + (size_t)ihi * d_hi_sz; d_sz = d_hi_sz; d_tp = (uint16_t)td_hi->ggml_type;
                } else if (ilo >= 0 && ihi < 0) {
                    if ((uint64_t)ilo >= n_dn_lo) die("dn_map_lo out of bounds");
                    pd = buf_d + (size_t)ilo * d_lo_sz; d_sz = d_lo_sz; d_tp = (uint16_t)td->ggml_type;
                } else {
                    fprintf(stderr, "Layer %d exp %u ambiguous dn_map: lo=%d hi=%d\n", l, e, ilo, ihi);
                    exit(1);
                }
            } else {
                pd = buf_d + (size_t)e * d_lo_sz; d_sz = d_lo_sz; d_tp = (uint16_t)td->ggml_type;
            }

            uint32_t raw_sz = g_sz + u_sz + d_sz;
            uint32_t stride = (uint32_t)q4_align_up(raw_sz, Q4_PAGE_SIZE);
            if ((exp_file_pos % Q4_PAGE_SIZE) != 0) die("unaligned exp_file_pos");

            if (e == 0 || e == Q4_N_EXPERTS - 1) {
                uint64_t h = 14695981039346656037ULL;
                h = q4_fnv1a_update(h, pg, g_sz);
                h = q4_fnv1a_update(h, pu, u_sz);
                h = q4_fnv1a_update(h, pd, d_sz);
                if (e == 0) ld->sample_hash_e0 = h;
                else        ld->sample_hash_e255 = h;
            }

            if (exp_recs) {
                Q4ExpertRec *er = &exp_recs[l * Q4_N_EXPERTS + e];
                er->file_offset  = exp_file_pos;
                er->stride_bytes = stride;
                er->gate_off     = 0;
                er->up_off       = g_sz;
                er->down_off     = g_sz + u_sz;
                er->gate_type    = g_tp;
                er->up_type      = u_tp;
                er->down_type    = d_tp;
                er->flags        = 0;
            }

            if (stride < layer_min_stride) layer_min_stride = stride;
            if (stride > layer_max_stride) layer_max_stride = stride;
            if (l < Q4_N_LAYERS) { if (stride > max_main_exp) max_main_exp = stride; }
            else                 { if (stride > max_mtp_exp)  max_mtp_exp  = stride; }

            if (wused + stride > wbuf_cap) {
                write_exact(fd_exp, wbuf, wused);
                wused = 0;
            }
            memcpy(wbuf + wused,               pg, g_sz);
            memcpy(wbuf + wused + g_sz,        pu, u_sz);
            memcpy(wbuf + wused + g_sz + u_sz, pd, d_sz);
            if (stride > raw_sz) memset(wbuf + wused + raw_sz, 0, stride - raw_sz);
            wused += stride;
            exp_file_pos += stride;
        }
        if (wused > 0) write_exact(fd_exp, wbuf, wused);

        free(buf_g); free(buf_u); free(buf_d);
        free(buf_g_hi); free(buf_u_hi); free(buf_d_hi);

        if ((l % 10) == 0 || l == Q4_N_LAYERS_ALL - 1) {
            printf("  L%02d packed (stride=%u..%u KiB, lo=%s/%s, hi_gu=%llu, hi_dn=%llu) @ %.2f GiB\n",
                   l, layer_min_stride / 1024, layer_max_stride / 1024,
                   q4_type_name(ld->gate_type), q4_type_name(ld->down_type),
                   (unsigned long long)n_gu_hi, (unsigned long long)n_dn_hi,
                   (double)exp_file_pos / (1024.0 * 1024.0 * 1024.0));
            fflush(stdout);
        }
    }

    ehdr.total_data_bytes   = exp_file_pos - (has_tiered_experts ? q4_align_up(ehdr.exp_dir_offset + ehdr.exp_dir_bytes, Q4_PAGE_SIZE) : Q4_PAGE_SIZE);
    ehdr.max_main_exp_bytes = max_main_exp;
    ehdr.max_mtp_exp_bytes  = max_mtp_exp;

    pwrite_exact(fd_exp, &ehdr, sizeof(ehdr), 0);
    if (exp_recs) {
        pwrite_exact(fd_exp, exp_recs, (size_t)ehdr.exp_dir_bytes, ehdr.exp_dir_offset);
        free(exp_recs);
    }
    fsync(fd_exp);
    close(fd_exp);
    close(fd_s1);

    free(wbuf); free(tensors);

    double t_exp_dt = now_sec() - t_exp0;
    printf("[Experts] Done in %.2fs (%.1f MB/s, total=%.3f GiB, main<=%u KiB, mtp<=%u KiB)\n",
           t_exp_dt, (double)ehdr.total_data_bytes / t_exp_dt / 1e6,
           (double)exp_file_pos / (1024.0 * 1024.0 * 1024.0),
           max_main_exp / 1024, max_mtp_exp / 1024);
    printf("[ALL DONE] Total packing time: %.2fs\n", now_sec() - t_start);
    return 0;
}
