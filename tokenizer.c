/*
 * tokenizer.c — Zero-Dependency Pure-C11 GPT-2 BPE Tokenizer for Qwen4-35B-A3B
 */

#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t hash_bytes(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_pair(const char *a, size_t la, const char *b, size_t lb) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < la; i++) { h ^= (uint8_t)a[i]; h *= 1099511628211ULL; }
    h ^= (uint8_t)' '; h *= 1099511628211ULL;
    for (size_t i = 0; i < lb; i++) { h ^= (uint8_t)b[i]; h *= 1099511628211ULL; }
    return h;
}

static int utf8_encode_cp(uint32_t cp, char out[4]) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    } else if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    } else if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    } else {
        out[0] = (char)(0xF0 | (cp >> 18));
        out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
}

static int utf8_decode_cp(const char *s, size_t len, uint32_t *out_cp) {
    if (len == 0) return 0;
    uint8_t c0 = (uint8_t)s[0];
    if (c0 < 0x80) { *out_cp = c0; return 1; }
    if ((c0 & 0xE0) == 0xC0 && len >= 2) {
        *out_cp = ((uint32_t)(c0 & 0x1F) << 6) | ((uint32_t)s[1] & 0x3F);
        return 2;
    }
    if ((c0 & 0xF0) == 0xE0 && len >= 3) {
        *out_cp = ((uint32_t)(c0 & 0x0F) << 12) | (((uint32_t)s[1] & 0x3F) << 6) | ((uint32_t)s[2] & 0x3F);
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0 && len >= 4) {
        *out_cp = ((uint32_t)(c0 & 0x07) << 18) | (((uint32_t)s[1] & 0x3F) << 12) |
                  (((uint32_t)s[2] & 0x3F) << 6) | ((uint32_t)s[3] & 0x3F);
        return 4;
    }
    *out_cp = c0;
    return 1;
}

static void init_gpt2_byte_tables(Q4Tokenizer *t) {
    for (int i = 0; i < 512; i++) t->unicode_to_byte[i] = -1;
    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33;  b <= 126; b++) direct[b] = true;
    for (int b = 161; b <= 172; b++) direct[b] = true;
    for (int b = 174; b <= 255; b++) direct[b] = true;

    int extra = 256;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(extra++);
        t->unicode_to_byte[cp] = (int16_t)b;
        t->byte_to_utf8_len[b] = (uint8_t)utf8_encode_cp(cp, t->byte_to_utf8[b]);
    }
}

static const Q4Tokenizer *g_sort_tok = NULL;
static int cmp_special_len_desc(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    uint32_t la = g_sort_tok->tok_offs[a + 1] - g_sort_tok->tok_offs[a];
    uint32_t lb = g_sort_tok->tok_offs[b + 1] - g_sort_tok->tok_offs[b];
    if (lb > la) return 1;
    if (lb < la) return -1;
    return (a > b) - (a < b);
}

int q4_tokenizer_init(Q4Tokenizer *t, const void *tok_blob, size_t tok_blob_bytes) {
    memset(t, 0, sizeof(*t));
    if (!tok_blob || tok_blob_bytes < 16) return -1;

    const uint8_t *p = (const uint8_t *)tok_blob;
    uint32_t vocab_size = 0, n_merges = 0;
    memcpy(&vocab_size, p, 4); p += 4;
    memcpy(&n_merges,   p, 4); p += 4;
    if (vocab_size != Q4_VOCAB_SIZE || n_merges != Q4_N_MERGES) {
        fprintf(stderr, "Tokenizer blob mismatch: vocab=%u merges=%u\n", vocab_size, n_merges);
        return -1;
    }

    t->vocab_size = vocab_size;
    t->n_merges   = n_merges;
    t->tok_offs   = (const uint32_t *)p; p += (size_t)(vocab_size + 1) * sizeof(uint32_t);
    t->tok_types  = (const int32_t *)p;  p += (size_t)vocab_size * sizeof(int32_t);
    t->merge_offs = (const uint32_t *)p; p += (size_t)(n_merges + 1) * sizeof(uint32_t);

    uint64_t tok_pool_bytes = 0, merge_pool_bytes = 0;
    memcpy(&tok_pool_bytes,   p, 8); p += 8;
    memcpy(&merge_pool_bytes, p, 8); p += 8;
    t->tok_pool   = (const char *)p; p += tok_pool_bytes;
    t->merge_pool = (const char *)p;

    init_gpt2_byte_tables(t);

    /* Build token -> id hash table (size = 1 << 19 = 524,288 slots, ~47% load) */
    uint32_t ht_sz = 1U << 19;
    t->tok_ht_mask = ht_sz - 1U;
    t->tok_ht_ids  = (int32_t *)malloc(ht_sz * sizeof(int32_t));
    if (!t->tok_ht_ids) return -1;
    memset(t->tok_ht_ids, 0xFF, ht_sz * sizeof(int32_t));

    uint32_t n_spec = 0;
    for (uint32_t id = 0; id < vocab_size; id++) {
        uint32_t off = t->tok_offs[id];
        uint32_t len = t->tok_offs[id + 1] - off;
        if (len > 0) {
            uint32_t slot = (uint32_t)hash_bytes(t->tok_pool + off, len) & t->tok_ht_mask;
            while (t->tok_ht_ids[slot] != -1) {
                int32_t prev = t->tok_ht_ids[slot];
                uint32_t poff = t->tok_offs[prev];
                uint32_t plen = t->tok_offs[prev + 1] - poff;
                if (plen == len && memcmp(t->tok_pool + poff, t->tok_pool + off, len) == 0) {
                    break; /* keep first */
                }
                slot = (slot + 1U) & t->tok_ht_mask;
            }
            if (t->tok_ht_ids[slot] == -1) t->tok_ht_ids[slot] = (int32_t)id;

            /* Special tokens: CONTROL (3) or USER_DEFINED (4) */
            if (t->tok_types[id] == 3 || t->tok_types[id] == 4) {
                n_spec++;
            }
        }
    }

    t->special_ids = (int32_t *)malloc((n_spec > 0 ? n_spec : 1) * sizeof(int32_t));
    if (!t->special_ids) return -1;
    t->n_special = 0;
    for (uint32_t id = 0; id < vocab_size; id++) {
        uint32_t len = t->tok_offs[id + 1] - t->tok_offs[id];
        if (len > 0 && (t->tok_types[id] == 3 || t->tok_types[id] == 4)) {
            t->special_ids[t->n_special++] = (int32_t)id;
        }
    }
    g_sort_tok = t;
    qsort(t->special_ids, t->n_special, sizeof(int32_t), cmp_special_len_desc);

    /* Build merge -> rank hash table (size = 1 << 19 = 524,288 slots) */
    t->merge_ht_mask  = ht_sz - 1U;
    t->merge_ht_ranks = (int32_t *)malloc(ht_sz * sizeof(int32_t));
    if (!t->merge_ht_ranks) return -1;
    memset(t->merge_ht_ranks, 0xFF, ht_sz * sizeof(int32_t));

    for (uint32_t rk = 0; rk < n_merges; rk++) {
        uint32_t off = t->merge_offs[rk];
        uint32_t len = t->merge_offs[rk + 1] - off;
        uint32_t slot = (uint32_t)hash_bytes(t->merge_pool + off, len) & t->merge_ht_mask;
        while (t->merge_ht_ranks[slot] != -1) {
            slot = (slot + 1U) & t->merge_ht_mask;
        }
        t->merge_ht_ranks[slot] = (int32_t)rk;
    }

    printf("[Tokenizer] Loaded %u tokens, %u merges, %u special tokens (RAM ~4.0 MiB hash tables)\n",
           t->vocab_size, t->n_merges, t->n_special);
    return 0;
}

void q4_tokenizer_free(Q4Tokenizer *t) {
    if (!t) return;
    free(t->tok_ht_ids);
    free(t->merge_ht_ranks);
    free(t->special_ids);
    memset(t, 0, sizeof(*t));
}

static int32_t lookup_token(const Q4Tokenizer *t, const char *s, size_t len) {
    uint32_t slot = (uint32_t)hash_bytes(s, len) & t->tok_ht_mask;
    while (t->tok_ht_ids[slot] != -1) {
        int32_t id = t->tok_ht_ids[slot];
        uint32_t off = t->tok_offs[id];
        uint32_t tlen = t->tok_offs[id + 1] - off;
        if (tlen == len && memcmp(t->tok_pool + off, s, len) == 0) return id;
        slot = (slot + 1U) & t->tok_ht_mask;
    }
    return -1;
}

static int32_t lookup_merge_rank(const Q4Tokenizer *t, const char *a, size_t la, const char *b, size_t lb) {
    size_t tot = la + 1 + lb;
    uint32_t slot = (uint32_t)hash_pair(a, la, b, lb) & t->merge_ht_mask;
    while (t->merge_ht_ranks[slot] != -1) {
        int32_t rk = t->merge_ht_ranks[slot];
        uint32_t off = t->merge_offs[rk];
        uint32_t mlen = t->merge_offs[rk + 1] - off;
        if (mlen == tot) {
            const char *ms = t->merge_pool + off;
            if (ms[la] == ' ' && memcmp(ms, a, la) == 0 && memcmp(ms + la + 1, b, lb) == 0) {
                return rk;
            }
        }
        slot = (slot + 1U) & t->merge_ht_mask;
    }
    return -1;
}

/* Unicode character classification for Qwen pre-tokenizer (ASCII + Latin-1/Ext + CJK + Combining) */
static bool is_uc_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) return true; /* Latin accented */
    if (cp >= 0x0370 && cp <= 0x052F) return true; /* Greek / Cyrillic */
    if (cp >= 0x3040 && cp <= 0x30FF) return true; /* Hiragana / Katakana */
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; /* CJK Unified */
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; /* Hangul */
    return false;
}

static bool is_uc_mark(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F);
}

static bool is_uc_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

static bool is_uc_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0x00A0;
}

static bool is_crlf(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

/* Match Qwen2/Qwen3.5/Qwen4 pre-tokenizer chunk starting at s[0..rem-1] */
static size_t next_qwen_chunk(const char *s, size_t rem) {
    if (rem == 0) return 0;

    /* 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[0] == '\'' && rem >= 2) {
        char c1 = (s[1] >= 'A' && s[1] <= 'Z') ? (char)(s[1] + 32) : s[1];
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (rem >= 3) {
            char c2 = (s[2] >= 'A' && s[2] <= 'Z') ? (char)(s[2] + 32) : s[2];
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }

    uint32_t cp0 = 0;
    int l0 = utf8_decode_cp(s, rem, &cp0);

    /* 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (is_uc_letter(cp0) || is_uc_mark(cp0)) {
        size_t pos = (size_t)l0;
        while (pos < rem) {
            uint32_t cp = 0; int l = utf8_decode_cp(s + pos, rem - pos, &cp);
            if (!is_uc_letter(cp) && !is_uc_mark(cp)) break;
            pos += (size_t)l;
        }
        return pos;
    }
    if (!is_crlf(cp0) && !is_uc_digit(cp0) && (size_t)l0 < rem) {
        uint32_t cp1 = 0; int l1 = utf8_decode_cp(s + l0, rem - (size_t)l0, &cp1);
        if (is_uc_letter(cp1) || is_uc_mark(cp1)) {
            size_t pos = (size_t)(l0 + l1);
            while (pos < rem) {
                uint32_t cp = 0; int l = utf8_decode_cp(s + pos, rem - pos, &cp);
                if (!is_uc_letter(cp) && !is_uc_mark(cp)) break;
                pos += (size_t)l;
            }
            return pos;
        }
    }

    /* 3. Single digit: \p{N} */
    if (is_uc_digit(cp0)) return (size_t)l0;

    /* 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    {
        size_t pos = 0;
        if (cp0 == ' ' && (size_t)l0 < rem) {
            uint32_t cp1 = 0; utf8_decode_cp(s + l0, rem - (size_t)l0, &cp1);
            if (!is_uc_space(cp1) && !is_uc_letter(cp1) && !is_uc_mark(cp1) && !is_uc_digit(cp1)) {
                pos = (size_t)l0;
            }
        }
        if (pos > 0 || (!is_uc_space(cp0) && !is_uc_letter(cp0) && !is_uc_mark(cp0) && !is_uc_digit(cp0))) {
            while (pos < rem) {
                uint32_t cp = 0; int l = utf8_decode_cp(s + pos, rem - pos, &cp);
                if (is_uc_space(cp) || is_uc_letter(cp) || is_uc_mark(cp) || is_uc_digit(cp)) break;
                pos += (size_t)l;
            }
            while (pos < rem && (s[pos] == '\r' || s[pos] == '\n')) pos++;
            return pos;
        }
    }

    /* 5. \s*[\r\n]+  or  \s+(?!\S)  or  \s+ */
    if (is_uc_space(cp0)) {
        size_t pos = 0;
        size_t last_crlf_end = 0;
        while (pos < rem) {
            uint32_t cp = 0; int l = utf8_decode_cp(s + pos, rem - pos, &cp);
            if (!is_uc_space(cp)) break;
            pos += (size_t)l;
            if (is_crlf(cp)) last_crlf_end = pos;
        }
        if (last_crlf_end > 0) return last_crlf_end;
        /* \s+(?!\S): if followed by non-space and len > 1, leave the last space for next chunk */
        if (pos < rem && pos > 1) {
            /* step back one ASCII space */
            return pos - 1;
        }
        return pos;
    }

    return (size_t)l0;
}

/* BPE encode a single pre-tokenized chunk */
typedef struct {
    int32_t prev;
    int32_t next;
    size_t  off;
    size_t  len;
} BpeSym;

static int bpe_encode_chunk(const Q4Tokenizer *t, const char *chunk, size_t chunk_len,
                            int32_t *out_ids, int max_out) {
    if (chunk_len == 0) return 0;

    /* Convert raw bytes to GPT-2 byte-unicode UTF-8 string */
    size_t max_u = chunk_len * 3 + 4;
    char *u = (char *)malloc(max_u);
    BpeSym *syms = (BpeSym *)malloc(chunk_len * sizeof(BpeSym));
    if (!u || !syms) { free(u); free(syms); return 0; }

    size_t ulen = 0;
    int n_syms = (int)chunk_len;
    for (int i = 0; i < n_syms; i++) {
        uint8_t b = (uint8_t)chunk[i];
        uint8_t bl = t->byte_to_utf8_len[b];
        syms[i].off  = ulen;
        syms[i].len  = bl;
        syms[i].prev = i - 1;
        syms[i].next = (i + 1 < n_syms) ? (i + 1) : -1;
        memcpy(u + ulen, t->byte_to_utf8[b], bl);
        ulen += bl;
    }

    /* Fast path: whole chunk is already in vocab (common for words!) */
    int32_t whole_id = lookup_token(t, u, ulen);
    if (whole_id >= 0) {
        free(u); free(syms);
        if (max_out > 0) { out_ids[0] = whole_id; return 1; }
        return 0;
    }

    /* Iterative lowest-rank BPE merge */
    for (;;) {
        int32_t best_rank = 0x7FFFFFFF;
        int best_i = -1;

        for (int i = 0; i != -1; i = syms[i].next) {
            int j = syms[i].next;
            if (j == -1) break;
            int32_t rk = lookup_merge_rank(t, u + syms[i].off, syms[i].len,
                                              u + syms[j].off, syms[j].len);
            if (rk >= 0 && rk < best_rank) {
                best_rank = rk;
                best_i = i;
            }
        }
        if (best_i == -1) break;

        /* Merge all non-overlapping adjacent occurrences with best_rank? Standard BPE merges best_i first (and same pair) */
        int j = syms[best_i].next;
        syms[best_i].len += syms[j].len;
        syms[best_i].next = syms[j].next;
        if (syms[j].next != -1) syms[syms[j].next].prev = best_i;
    }

    int count = 0;
    for (int i = 0; i != -1; i = syms[i].next) {
        int32_t id = lookup_token(t, u + syms[i].off, syms[i].len);
        if (id >= 0) {
            if (count < max_out) out_ids[count] = id;
            count++;
        } else {
            /* Fallback byte-by-byte */
            size_t p = syms[i].off, end = syms[i].off + syms[i].len;
            while (p < end) {
                uint32_t cp = 0; int l = utf8_decode_cp(u + p, end - p, &cp);
                int32_t bid = lookup_token(t, u + p, (size_t)l);
                if (bid >= 0 && count < max_out) out_ids[count++] = bid;
                p += (size_t)l;
            }
        }
    }

    free(u);
    free(syms);
    return count;
}

int q4_tokenizer_encode(const Q4Tokenizer *t, const char *text, size_t text_len,
                        int32_t *out_ids, int max_out, bool parse_special) {
    int total = 0;
    size_t pos = 0;

    while (pos < text_len && total < max_out) {
        /* Try matching special tokens first (longest-first) */
        if (parse_special && (text[pos] == '<' || text[pos] == '[')) {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            for (uint32_t s = 0; s < t->n_special; s++) {
                int32_t sid = t->special_ids[s];
                uint32_t off = t->tok_offs[sid];
                uint32_t slen = t->tok_offs[sid + 1] - off;
                if (slen <= text_len - pos && memcmp(text + pos, t->tok_pool + off, slen) == 0) {
                    matched_id  = sid;
                    matched_len = slen;
                    break;
                }
            }
            if (matched_id >= 0) {
                out_ids[total++] = matched_id;
                pos += matched_len;
                continue;
            }
        }

        /* Find end of plain text before next potential special token */
        size_t seg_end = text_len;
        if (parse_special) {
            for (size_t p = pos; p < text_len; p++) {
                if (text[p] == '<' || text[p] == '[') {
                    bool is_sp = false;
                    for (uint32_t s = 0; s < t->n_special; s++) {
                        int32_t sid = t->special_ids[s];
                        uint32_t off = t->tok_offs[sid];
                        uint32_t slen = t->tok_offs[sid + 1] - off;
                        if (slen <= text_len - p && memcmp(text + p, t->tok_pool + off, slen) == 0) {
                            is_sp = true;
                            break;
                        }
                    }
                    if (is_sp) { seg_end = p; break; }
                }
            }
        }

        while (pos < seg_end && total < max_out) {
            size_t clen = next_qwen_chunk(text + pos, seg_end - pos);
            if (clen == 0) clen = 1;
            int n = bpe_encode_chunk(t, text + pos, clen, out_ids + total, max_out - total);
            total += n;
            pos += clen;
        }
    }
    return total;
}

int q4_tokenizer_decode_piece(const Q4Tokenizer *t, int32_t token_id, char *out_buf, int out_cap) {
    if (token_id < 0 || (uint32_t)token_id >= t->vocab_size || out_cap <= 0) return 0;
    uint32_t off = t->tok_offs[token_id];
    uint32_t len = t->tok_offs[token_id + 1] - off;
    const char *s = t->tok_pool + off;

    /* Special tokens return raw string directly */
    if (t->tok_types[token_id] == 3 || t->tok_types[token_id] == 4) {
        int cp_len = (int)len < out_cap ? (int)len : out_cap;
        memcpy(out_buf, s, (size_t)cp_len);
        return cp_len;
    }

    int written = 0;
    size_t pos = 0;
    while (pos < len && written < out_cap) {
        uint32_t cp = 0;
        int l = utf8_decode_cp(s + pos, len - pos, &cp);
        if (cp < 512 && t->unicode_to_byte[cp] >= 0) {
            out_buf[written++] = (char)(uint8_t)t->unicode_to_byte[cp];
        } else {
            int cp_l = (written + l <= out_cap) ? l : (out_cap - written);
            memcpy(out_buf + written, s + pos, (size_t)cp_l);
            written += cp_l;
        }
        pos += (size_t)l;
    }
    return written;
}

const char *q4_think_effort_name(Q4ThinkEffort effort) {
    switch (effort) {
        case Q4_THINK_LOW:   return "low";
        case Q4_THINK_HIGH:  return "high";
        case Q4_THINK_XHIGH: return "xhigh";
        case Q4_THINK_OFF:
        default:             return "off";
    }
}

bool q4_parse_think_effort(const char *s, Q4ThinkEffort *out) {
    if (!s || !out) return false;
    if (strcmp(s, "off") == 0 || strcmp(s, "0") == 0 || strcmp(s, "none") == 0) {
        *out = Q4_THINK_OFF;   return true;
    }
    if (strcmp(s, "low") == 0 || strcmp(s, "1") == 0) {
        *out = Q4_THINK_LOW;   return true;
    }
    if (strcmp(s, "high") == 0 || strcmp(s, "on") == 0 || strcmp(s, "2") == 0) {
        *out = Q4_THINK_HIGH;  return true;
    }
    if (strcmp(s, "xhigh") == 0 || strcmp(s, "max") == 0 || strcmp(s, "3") == 0) {
        *out = Q4_THINK_XHIGH; return true;
    }
    return false;
}

int q4_format_chat_prompt(const char *system_prompt, const char *user_prompt,
                          Q4ThinkEffort effort, bool emit_effort_header,
                          char *out_buf, size_t out_cap) {
    int n = 0;
    if (emit_effort_header) {
        n += snprintf(out_buf + n, out_cap - (size_t)n,
                      "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n",
                      q4_think_effort_name(effort));
    }
    if (system_prompt && system_prompt[0]) {
        n += snprintf(out_buf + n, out_cap - (size_t)n,
                      "<|im_start|>system\n%s<|im_end|>\n", system_prompt);
    }
    if (effort == Q4_THINK_OFF) {
        n += snprintf(out_buf + n, out_cap - (size_t)n,
                      "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>",
                      user_prompt);
    } else {
        n += snprintf(out_buf + n, out_cap - (size_t)n,
                      "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>",
                      user_prompt);
    }
    return n;
}
