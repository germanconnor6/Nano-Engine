#ifndef QWEN4_TOKENIZER_H
#define QWEN4_TOKENIZER_H

#include "qwen4_config.h"

typedef struct {
    uint32_t  vocab_size;
    uint32_t  n_merges;

    /* Pointers into tok_blob (owned by Q4ModelWeights) */
    const uint32_t *tok_offs;
    const int32_t  *tok_types;
    const char     *tok_pool;

    const uint32_t *merge_offs;
    const char     *merge_pool;

    /* Open-addressing hash tables (O(1) lookup) */
    uint32_t  tok_ht_mask;
    int32_t  *tok_ht_ids;        /* -1 = empty */

    uint32_t  merge_ht_mask;
    int32_t  *merge_ht_ranks;    /* -1 = empty, else merge rank 0..n_merges-1 */

    /* Special tokens list (token_type == 3 CONTROL or 4 USER_DEFINED, sorted longest-first) */
    int32_t  *special_ids;
    uint32_t  n_special;

    /* GPT-2 byte <-> UTF-8 string tables */
    char      byte_to_utf8[256][4];
    uint8_t   byte_to_utf8_len[256];
    int16_t   unicode_to_byte[512]; /* maps codepoints 0..511 -> 0..255 or -1 */
} Q4Tokenizer;

int  q4_tokenizer_init(Q4Tokenizer *t, const void *tok_blob, size_t tok_blob_bytes);
void q4_tokenizer_free(Q4Tokenizer *t);

/* Encode UTF-8 text (recognizing special tokens like <|im_start|>, <|im_end|>, <think>) */
int  q4_tokenizer_encode(const Q4Tokenizer *t, const char *text, size_t text_len,
                         int32_t *out_ids, int max_out, bool parse_special);

/* Decode one token ID into raw UTF-8 bytes; returns byte length written (not NUL-terminated) */
int  q4_tokenizer_decode_piece(const Q4Tokenizer *t, int32_t token_id, char *out_buf, int out_cap);

/* Native Qwen 4 reasoning effort levels (from tokenizer.chat_template) */
typedef enum {
    Q4_THINK_OFF   = 0,
    Q4_THINK_LOW   = 1,
    Q4_THINK_HIGH  = 2,
    Q4_THINK_XHIGH = 3
} Q4ThinkEffort;

const char *q4_think_effort_name(Q4ThinkEffort effort);
bool        q4_parse_think_effort(const char *s, Q4ThinkEffort *out);

/* Format a single-turn or multi-turn ChatML prompt using Qwen 4's exact official template */
int  q4_format_chat_prompt(const char *system_prompt, const char *user_prompt,
                           Q4ThinkEffort effort, bool emit_effort_header,
                           char *out_buf, size_t out_cap);

#endif /* QWEN4_TOKENIZER_H */
