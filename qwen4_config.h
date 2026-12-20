#ifndef QWEN4_CONFIG_H
#define QWEN4_CONFIG_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

/* ============================================================================
 * Qwen4-35B-A3B (qwen4exp) — Hardcoded Bare-Metal Architecture Constants
 * Target: NVIDIA Jetson Orin Nano (ARM64 Cortex-A78AE + Ampere sm_87, 8 GB)
 * ============================================================================ */

#define Q4_FIXED_MAGIC      0x344E5751U  /* "QWN4" */
#define Q4_EXPERTS_MAGIC    0x50584551U  /* "QEXP" */
#define Q4_FORMAT_VERSION   1U
#define Q4_PAGE_SIZE        4096ULL
#define Q4_TENSOR_ALIGN     256ULL

/* Hardcoded Qwen4-35B-A3B hyperparameters (verified from GGUF v3 metadata) */
#define Q4_N_LAYERS         40
#define Q4_N_LAYERS_ALL     41           /* L0..L39 main + L40 MTP (nextn) */
#define Q4_D_MODEL          2048
#define Q4_HC_COUNT         4
#define Q4_HC_DIM           8192         /* Q4_HC_COUNT * Q4_D_MODEL */
#define Q4_HC_LOW_RANK      256

/* Full Attention + QSA Indexer (every 4th layer: 3,7,11,15,19,23,27,31,35,39 + 40) */
#define Q4_FULL_ATTN_INT    4
#define Q4_N_ATTN_LAYERS    10
#define Q4_N_SSM_LAYERS     30
#define Q4_N_HEADS          16
#define Q4_N_KV_HEADS       2
#define Q4_HEAD_DIM         256
#define Q4_KV_Q8_VEC_BYTES  272ULL /* 256 int8 + 8 fp16 scales = 272 B (16B aligned) */
#define Q4_KV_F16_VEC_BYTES 512ULL /* 256 fp16 = 512 B */
#define Q4_KV_MAX_SPLITS    32
#define Q4_ROPE_DIM         64
#define Q4_ROPE_FREQ_BASE   10000000.0f
#define Q4_RMS_EPS          1.0e-6f

#define Q4_IDX_N_HEADS      4
#define Q4_IDX_HEAD_DIM     128
#define Q4_IDX_TOP_K        2048
#define Q4_IDX_COMPRESS     4

/* Gated DeltaNet / Recurrent SSM (30 layers) */
#define Q4_SSM_CONV_K       4
#define Q4_SSM_STATE_DIM    128          /* head_k_dim = head_v_dim = 128 */
#define Q4_SSM_N_K_HEADS    16           /* group_count */
#define Q4_SSM_N_V_HEADS    32           /* time_step_rank */
#define Q4_SSM_INNER_DIM    4096         /* 32 * 128 */
#define Q4_SSM_CONV_DIM     8192         /* 2*(16*128) + 32*128 */

/* MoE FFN */
#define Q4_N_EXPERTS        256
#define Q4_N_EXPERTS_USED   8
#define Q4_D_FF_EXP         512
#define Q4_D_FF_SHEXP       512

/* Per-Layer N-Gram Embeddings (PLE, active on layer 1 only) */
#define Q4_PLE_LAYER        1
#define Q4_PLE_NGRAM_SIZE   3
#define Q4_PLE_HEADS_PER_NG 8
#define Q4_PLE_N_HEADS      16           /* (ngram_size - 1) * heads_per_ngram */
#define Q4_PLE_DIM          128
#define Q4_PLE_CONV_K       4
#define Q4_PLE_ROW_BYTES    72           /* 128 elems in IQ4_NL = 4 * 18 B */

/* Tokenizer */
#define Q4_VOCAB_SIZE       248320
#define Q4_N_MERGES         247587
#define Q4_TOK_PAD          248044
#define Q4_TOK_IM_START     248045
#define Q4_TOK_IM_END       248046
#define Q4_TOK_IMAGE_PAD    248056
#define Q4_TOK_TOOL_CALL    248058
#define Q4_TOK_TOOL_CALL_END 248059
#define Q4_TOK_TOOL_RESP    248066
#define Q4_TOK_TOOL_RESP_END 248067
#define Q4_TOK_THINK_START  248068
#define Q4_TOK_THINK_END    248069

/* Helper: is layer L recurrent (Gated DeltaNet) or Full-Attention? */
static inline bool q4_is_recurrent_layer(int layer) {
    return (layer >= 0 && layer < Q4_N_LAYERS) && (((layer + 1) % Q4_FULL_ATTN_INT) != 0);
}

static inline int q4_full_attn_index(int layer) {
    if (layer < 0 || layer >= Q4_N_LAYERS || q4_is_recurrent_layer(layer)) return -1;
    return (layer + 1) / Q4_FULL_ATTN_INT - 1;
}

static inline int q4_ssm_index(int layer) {
    if (!q4_is_recurrent_layer(layer)) return -1;
    return layer - (layer / Q4_FULL_ATTN_INT);
}

/* GGML quantization type IDs (UD-Q3_K_XL + TernaryNet T-Qwen4-35B-A3B) */
enum Q4GgmlType {
    Q4_TYPE_F32    = 0,
    Q4_TYPE_F16    = 1,
    Q4_TYPE_Q8_0   = 8,
    Q4_TYPE_Q4_K   = 12,
    Q4_TYPE_Q6_K   = 14,
    Q4_TYPE_IQ4_NL = 20,
    Q4_TYPE_IQ3_S  = 21,
    Q4_TYPE_IQ4_XS = 23,
    Q4_TYPE_I32    = 26,
    Q4_TYPE_BF16   = 30,
    Q4_TYPE_P5_1   = 64, /* 128 weights {-2..2} * d, 40 B (2.5 bpw) */
    Q4_TYPE_U27_1  = 66, /* 128 weights {-13..13} * d, 80 B (5.0 bpw) */
    Q4_TYPE_T3_2   = 67, /* 512 weights {-1,0,1} * D[k], 108 B (1.6875 bpw) */
    Q4_TYPE_U81_1  = 68, /* 128 weights {-40..40} * d, 108 B (6.75 bpw) */
    Q4_TYPE_Q4_K_P3 = 70, /* 256 weights: Q4_K top 3-bit plane (112 B, 3.50 bpw) */
    Q4_TYPE_Q4_K_P2 = 71, /* 256 weights: Q4_K top 2-bit plane (80 B, 2.50 bpw) */
};

static inline void q4_type_block_info(uint32_t t, uint32_t *block_elems, uint32_t *block_bytes) {
    switch (t) {
        case Q4_TYPE_F32:    *block_elems = 1;   *block_bytes = 4;   break;
        case Q4_TYPE_I32:    *block_elems = 1;   *block_bytes = 4;   break;
        case Q4_TYPE_F16:    *block_elems = 1;   *block_bytes = 2;   break;
        case Q4_TYPE_BF16:   *block_elems = 1;   *block_bytes = 2;   break;
        case Q4_TYPE_Q8_0:   *block_elems = 32;  *block_bytes = 34;  break;
        case Q4_TYPE_Q4_K:   *block_elems = 256; *block_bytes = 144; break;
        case Q4_TYPE_Q6_K:   *block_elems = 256; *block_bytes = 210; break;
        case Q4_TYPE_IQ4_NL: *block_elems = 32;  *block_bytes = 18;  break;
        case Q4_TYPE_IQ3_S:  *block_elems = 256; *block_bytes = 110; break;
        case Q4_TYPE_IQ4_XS: *block_elems = 256; *block_bytes = 136; break;
        case Q4_TYPE_P5_1:   *block_elems = 128; *block_bytes = 40;  break;
        case Q4_TYPE_U27_1:  *block_elems = 128; *block_bytes = 80;  break;
        case Q4_TYPE_T3_2:    *block_elems = 512; *block_bytes = 108; break;
        case Q4_TYPE_U81_1:   *block_elems = 128; *block_bytes = 108; break;
        case Q4_TYPE_Q4_K_P3: *block_elems = 256; *block_bytes = 112; break;
        case Q4_TYPE_Q4_K_P2: *block_elems = 256; *block_bytes = 80;  break;
        default:              *block_elems = 0;   *block_bytes = 0;   break;
    }
}

static inline const char *q4_type_name(uint32_t t) {
    switch (t) {
        case Q4_TYPE_F32:    return "F32";
        case Q4_TYPE_I32:    return "I32";
        case Q4_TYPE_F16:    return "F16";
        case Q4_TYPE_BF16:   return "BF16";
        case Q4_TYPE_Q8_0:   return "Q8_0";
        case Q4_TYPE_Q4_K:   return "Q4_K";
        case Q4_TYPE_Q6_K:   return "Q6_K";
        case Q4_TYPE_IQ4_NL: return "IQ4_NL";
        case Q4_TYPE_IQ3_S:  return "IQ3_S";
        case Q4_TYPE_IQ4_XS: return "IQ4_XS";
        case Q4_TYPE_P5_1:   return "P5_1";
        case Q4_TYPE_U27_1:  return "U27_1";
        case Q4_TYPE_T3_2:    return "T3_2";
        case Q4_TYPE_U81_1:   return "U81_1";
        case Q4_TYPE_Q4_K_P3: return "Q4_K_P3";
        case Q4_TYPE_Q4_K_P2: return "Q4_K_P2";
        default:              return "UNKNOWN";
    }
}

/* Deterministic tensor slot IDs (zero string lookup at inference time) */
enum Q4TensorSlot {
    /* Globals (layer = -1) */
    Q4_SLOT_TOKEN_EMBD = 0,
    Q4_SLOT_OUTPUT,
    Q4_SLOT_OUTPUT_HC_NORM,
    Q4_SLOT_OUTPUT_HC_DOWN,
    Q4_SLOT_OUTPUT_HC_UP,

    /* Common per-layer Hyper-Connections */
    Q4_SLOT_HC_ATTN_NORM,
    Q4_SLOT_HC_ATTN_DOWN_INJECT,
    Q4_SLOT_HC_ATTN_UP,
    Q4_SLOT_HC_FFN_NORM,
    Q4_SLOT_HC_FFN_DOWN_INJECT,
    Q4_SLOT_HC_FFN_UP,

    /* Common per-layer MoE Router + Shared Expert */
    Q4_SLOT_FFN_GATE_INP,
    Q4_SLOT_FFN_GATE_INP_SHEXP,
    Q4_SLOT_FFN_GATE_SHEXP,
    Q4_SLOT_FFN_UP_SHEXP,
    Q4_SLOT_FFN_DOWN_SHEXP,

    /* Recurrent SSM / Gated DeltaNet (30 layers) */
    Q4_SLOT_ATTN_QKV_GATE,
    Q4_SLOT_SSM_BETA_ALPHA,
    Q4_SLOT_SSM_CONV1D,
    Q4_SLOT_SSM_A,
    Q4_SLOT_SSM_DT_BIAS,
    Q4_SLOT_SSM_NORM,
    Q4_SLOT_SSM_OUT,

    /* Full Attention + QSA Indexer (10 main layers + L40 MTP) */
    Q4_SLOT_ATTN_Q,
    Q4_SLOT_ATTN_K,
    Q4_SLOT_ATTN_V,
    Q4_SLOT_ATTN_Q_NORM,
    Q4_SLOT_ATTN_K_NORM,
    Q4_SLOT_ATTN_OUTPUT,
    Q4_SLOT_IDX_Q_PROJ,
    Q4_SLOT_IDX_K_PROJ,
    Q4_SLOT_IDX_Q_NORM,
    Q4_SLOT_IDX_K_NORM,

    /* PLE Module (Layer 1 only) */
    Q4_SLOT_PLE_KEY,
    Q4_SLOT_PLE_VALUE,
    Q4_SLOT_PLE_CONV1D,
    Q4_SLOT_PLE_NORM_CONV,
    Q4_SLOT_PLE_NORM_KEY,
    Q4_SLOT_PLE_NORM_QUERY,

    /* MTP NextN (Layer 40 only) */
    Q4_SLOT_NEXTN_EH_PROJ,
    Q4_SLOT_NEXTN_ENORM,
    Q4_SLOT_NEXTN_HNORM,
    Q4_SLOT_NEXTN_HC_HEAD_NORM,
    Q4_SLOT_NEXTN_HC_HEAD_DOWN,
    Q4_SLOT_NEXTN_HC_HEAD_UP,

    /* Optional v2 globals (TernaryNet T-Qwen4) — MUST stay at end for v1 Q3 compat! */
    Q4_SLOT_OUTPUT_HI,        /* Optional split LM head hi (U81_1, 40960 rows) */
    Q4_SLOT_OUTPUT_LO,        /* Optional split LM head lo (U27_1, 207360 rows) */
    Q4_SLOT_OUTPUT_FWD_PERM,  /* Optional I32[248320]: packed_row -> vocab_id */
    Q4_SLOT_HDMD_SIGNS,       /* Optional F32[6912]: Hadamard signs [256|512|2048|4096] */

    Q4_SLOT_COUNT
};

/* ============================================================================
 * Binary File Formats (100% 4KB-aligned for O_DIRECT & zero-copy NVMe DMA)
 * ============================================================================ */

typedef struct {
    char     name[64];
    int32_t  layer;         /* -1 = global, 0..39 = main, 40 = MTP */
    uint16_t slot;          /* enum Q4TensorSlot */
    uint16_t ggml_type;     /* enum Q4GgmlType */
    uint32_t n_dims;
    uint32_t section;       /* 0 = GPU main slab, 1 = GPU MTP slab */
    uint64_t dims[4];
    uint64_t nbytes;
    uint64_t slab_offset;   /* 256B-aligned offset within its GPU slab */
    uint64_t fnv1a_hash;    /* 64-bit FNV-1a checksum of raw tensor bytes */
} Q4TensorDesc;

typedef union {
    struct {
        uint32_t magic;
        uint32_t version;
        uint32_t n_layers;
        uint32_t n_layers_all;
        uint32_t n_fixed_tensors;
        uint32_t vocab_size;
        uint32_t n_merges;
        uint32_t eos_token_id;
        uint32_t pad_token_id;
        uint32_t ple_eos_token_id;
        uint32_t ple_image_token_id;
        uint32_t ple_n_heads;

        /* PLE N-gram hashing & Shard 2 in-place NVMe reference (ZERO duplication) */
        uint64_t ple_multipliers[4];
        uint32_t ple_head_offsets[16];
        uint32_t ple_head_vocab_sizes[16];
        uint64_t ple_shard2_data_offset;
        uint64_t ple_shard2_nbytes;
        uint64_t ple_shard2_rows;
        char     ple_shard2_path[256];

        /* Section offsets/sizes in qwen4_fixed.bin (all 4096-byte aligned) */
        uint64_t dir_offset;             /* Q4TensorDesc[n_fixed_tensors] */
        uint64_t dir_bytes;
        uint64_t tok_offset;             /* Tokenizer CPU blob */
        uint64_t tok_bytes;
        uint64_t gpu_main_offset;        /* Main fixed weights (L0..L39 + globals) */
        uint64_t gpu_main_bytes;         /* Includes token_embd at the tail */
        uint64_t gpu_main_no_embd_bytes; /* Prefix size if token_embd streamed */
        uint64_t tok_embd_slab_offset;   /* 4KB-aligned offset of token_embd in main slab */
        uint64_t tok_embd_nbytes;
        uint64_t gpu_mtp_offset;         /* Optional L40 MTP fixed weights */
        uint64_t gpu_mtp_bytes;
    };
    uint8_t _raw[4096];
} Q4FixedHeader;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Q4FixedHeader) == 4096, "Q4FixedHeader must be exact 4096 bytes");
#endif

typedef struct {
    uint64_t layer_file_offset;      /* 4096-aligned offset in qwen4_experts.bin */
    uint32_t expert_stride_bytes;    /* Exact multiple of 4096 B: gate + up + down */
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t gate_off;               /* 0 */
    uint32_t up_off;                 /* gate_bytes */
    uint32_t down_off;               /* gate_bytes + up_bytes */
    uint16_t gate_type;
    uint16_t up_type;
    uint16_t down_type;
    uint16_t reserved;
    uint64_t sample_hash_e0;         /* FNV-1a of expert 0 [gate|up|down] */
    uint64_t sample_hash_e255;       /* FNV-1a of expert 255 [gate|up|down] */
} Q4ExpertLayerDesc;                 /* 64 bytes */

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Q4ExpertLayerDesc) == 64, "Q4ExpertLayerDesc must be 64 bytes");
#endif

/* Per-expert record (used directly in v2 mixed-precision files, synthesized from layers[] for v1) */
typedef struct {
    uint64_t file_offset;            /* 4096-aligned offset in qwen4_experts.bin */
    uint32_t stride_bytes;           /* 4096-aligned total read size for this expert */
    uint32_t gate_off;               /* 0 */
    uint32_t up_off;                 /* gate_bytes */
    uint32_t down_off;               /* gate_bytes + up_bytes */
    uint16_t gate_type;
    uint16_t up_type;
    uint16_t down_type;
    uint16_t flags;
} Q4ExpertRec;                       /* 32 bytes */

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Q4ExpertRec) == 32, "Q4ExpertRec must be 32 bytes");
#endif

#define Q4_EXPERTS_VERSION_V2 2U

typedef union {
    struct {
        uint32_t          magic;
        uint32_t          version;   /* 1 = uniform per-layer (Q3), 2 = per-expert Q4ExpertRec table (T-Qwen4) */
        uint32_t          n_layers_all;
        uint32_t          n_experts;
        uint64_t          total_data_bytes;
        Q4ExpertLayerDesc layers[Q4_N_LAYERS_ALL];
        /* v2 extension fields (all 0 in v1 files) */
        uint64_t          exp_dir_offset;
        uint64_t          exp_dir_bytes;
        uint32_t          max_main_exp_bytes;
        uint32_t          max_mtp_exp_bytes;
    };
    uint8_t _raw[4096];
} Q4ExpertsHeader;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Q4ExpertsHeader) == 4096, "Q4ExpertsHeader must be exact 4096 bytes");
#endif

/* Fast O(1) FNV-1a 64-bit hash helper */
static inline uint64_t q4_fnv1a_update(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t q4_fnv1a64(const void *data, size_t n) {
    return q4_fnv1a_update(14695981039346656037ULL, data, n);
}

static inline uint64_t q4_align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

#endif /* QWEN4_CONFIG_H */
