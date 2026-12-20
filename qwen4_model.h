#ifndef QWEN4_MODEL_H
#define QWEN4_MODEL_H

#include "qwen4_config.h"
#include "loader.h"
#include "tokenizer.h"
#include "nvme_stream.h"
#include <cuda_runtime.h>

#define Q4_MAX_CTX_LIMIT 65536

typedef struct {
    float    temperature;
    int      top_k;
    float    top_p;
    float    repeat_penalty;
    uint64_t rng_state;
} Q4SampleParams;

typedef struct {
    int      prompt_tokens;
    double   prompt_sec;
    int      decode_tokens;
    double   decode_sec;
    uint64_t nvme_hits;
    uint64_t nvme_misses;
    uint64_t nvme_bytes;
    double   nvme_io_sum_s;
    double   nvme_wait_s;
    double   nvme_max_batch_ms;
    double   ple_io_sum_s;
    uint64_t ple_batches;
    int      mtp_draft_k;       /* 0 = OFF, 1 = B=2 (1 draft), 2 = B=3 (2 chained drafts) */
    int      mtp_steps;         /* Number of B=2 or B=3 verification steps */
    int      mtp_drafts;        /* Total draft tokens proposed */
    int      mtp_accepted;      /* Total draft tokens accepted */
    uint64_t exp_kept_total;    /* Total routed experts actually executed (after pruning) */
    uint64_t exp_calls_total;   /* Total token-layer router evaluations */
    uint64_t embd_hits;         /* Zero-RAM token_embd mini-cache hits */
    uint64_t embd_misses;       /* Zero-RAM token_embd O_DIRECT reads */
    double   embd_io_s;         /* Total O_DIRECT read time for token_embd */
    uint64_t pf_issued;         /* Inter-layer lookahead prefetches issued */
    uint64_t pf_used;           /* Lookahead prefetches actually used (ready + joined) */
    uint64_t pf_ready_hits;     /* Completed in background before target layer asked (0ms wait) */
    uint64_t pf_joined;         /* Still in flight when target layer asked (partial wait) */
    uint64_t pf_cancelled;      /* Wrong predictions aborted early */
} Q4Telemetry;

typedef struct {
    Q4ModelWeights weights;
    Q4Tokenizer    tok;
    Q4NvmeStream   nvme;

    int            max_ctx;
    int            cur_pos;
    int            prefill_batch;   /* 1..1024 */
    uint16_t       kv_type;         /* Q4_TYPE_Q8_0 (INT8, default) or Q4_TYPE_F16 */
    int32_t       *token_history;
    int            mtp_draft_k;     /* 0, 1, or 2 */
    int            active_experts;  /* 1..8 routed experts max per token-layer (default 8) */
    float          exp_min_ratio;   /* 0=off; >0 prunes experts with w < exp_min_ratio * w[0] */
    int            lookahead_mode;  /* 0=off, 1=fast (L.d_cur->L+1 router), 2=full (L+1 HC_ffn+router) */
    int            lookahead_max;   /* Max predicted cold misses prefetched per layer */
    uint64_t       stat_exp_kept;
    uint64_t       stat_exp_calls;
    int            n_state_slots;   /* 1 (mtp=0), 2 (mtp=1), 3 (mtp=2) */
    int            active_slot;     /* 0..n_state_slots-1: zero-copy ping-pong rollback */

    /* CUDA stream and router sync events */
    cudaStream_t   stream;
    cudaEvent_t    ev_router;
    cudaEvent_t    ev_pf_router;

    /* Per-layer persistent KV caches on GPU ([max_ctx, 2, 256] FP16 or Q8_KV) + Split-K scratch */
    void          *d_k_cache[Q4_N_ATTN_LAYERS];
    void          *d_v_cache[Q4_N_ATTN_LAYERS];
    void          *d_k_cache_mtp;                  /* (blk.40) */
    void          *d_v_cache_mtp;                  /* (blk.40) */
    float         *d_attn_split;                   /* Split-K FlashDecoding scratch (1.51 MiB) */

    /* Ping-pong recurrent states: 1 slot (mtp=0), 2 slots (mtp=1), 3 slots (mtp=2) */
    float         *d_ssm_state[3][Q4_N_SSM_LAYERS];/* [32, 128, 128] FP32 */
    float         *d_ssm_conv[3][Q4_N_SSM_LAYERS]; /* [3, 8192] FP32 */
    float         *d_ple_hist[3];                  /* [9, 8192] FP32 (Layer 1) */

    /* Unified row-major activation buffers:
     *   Full-batch [max_batch, dim] for cross-subblock tensors (26 MiB @ B=512)
     *   Micro-batch [micro_batch <= 128, dim] aliased union for Sub-block A / HC / MTP (24 MiB) */
    int            max_batch;       /* max(prefill_batch, 3) */
    int            micro_batch;     /* min(max_batch, Q4_PREFILL_MICRO_BATCH) */
    void          *d_micro_union;   /* [micro_batch, 128 KiB] shared scratch for SSM / Attn / PLE / EH */
    float         *d_embd;          /* alias -> d_ffn_out [max_batch, 2048] */
    float         *d_res_hc;        /* [max_batch, 8192] */
    float         *d_xn;            /* [micro_batch, 8192] */
    float         *d_lo_inj;        /* [max_batch, 260] */
    float         *d_hc_gate;       /* [micro_batch, 8192] */
    float         *d_cur;           /* [max_batch, 2048] */
    float         *d_qkvz;          /* union [micro_batch, 12288] */
    float         *d_ba;            /* union [micro_batch, 64] */
    float         *d_qkv_out;       /* union [micro_batch, 8192] */
    float         *d_ssm_out;       /* union [micro_batch, 4096] */
    float         *d_ssm_norm;      /* union [micro_batch, 4096] */
    float         *d_block_out;     /* alias -> d_ffn_out [max_batch, 2048] */
    float         *d_qfull;         /* union [micro_batch, 8192] */
    float         *d_k;             /* union [micro_batch, 512] */
    float         *d_v;             /* union [micro_batch, 512] */
    float         *d_q_rot;         /* union [micro_batch, 4096] */
    float         *d_attn_gate;     /* union [micro_batch, 4096] */
    float         *d_attn_cat;      /* union [micro_batch, 4096] */
    float         *d_ple_emb;       /* union [micro_batch, 2048] */
    float         *d_router_logits; /* [max_batch, 256] */
    float         *d_shexp_gate;    /* [max_batch] */
    float         *d_ffn_mid;       /* [max_batch, 512] */
    float         *d_ffn_out;       /* [max_batch, 2048] */
    float         *d_pf_lo_inj;     /* [3, 260] scratch for lookahead mode 2 */
    float         *d_pf_cur;        /* [3, 2048] scratch for lookahead mode 2 */

    /* MTP blk.40 working buffers (allocated only when mtp_draft_k > 0) */
    float         *d_res_hc_mtp;    /* [3, 8192] decode/catch-up only (prefill runs in-place on d_res_hc!) */
    float         *d_eh_in;         /* union [micro_batch * 4, 4096] */
    float         *d_h_mtp_in;      /* [3, 8192] decode/catch-up only */
    float         *d_h_pending;     /* [8192] target h_{cur_pos - 1} */
    float         *d_h_mtp_chain;   /* [8192] blk.40 draft-1 residual for draft-2 chaining */
    float         *d_h_nextn[3];    /* [8192] saved target h after L39 for tok 0, 1, 2 */

    /* Heap scratch for large-batch prefill host routing & PLE (avoids large stack frames) */
    uint64_t      *h_ple_rows_tmp;  /* [max_batch * Q4_PLE_N_HEADS] */
    int32_t       *h_pruned_ids;    /* [max_batch * Q4_N_EXPERTS_USED] */
    float         *h_pruned_w;      /* [max_batch * Q4_N_EXPERTS_USED] */
    int           *h_pruned_n;      /* [max_batch] */

    /* Zero-copy control slab (16 KiB: tok_ids, router top8, CSR expert-token lists) */
    void          *h_ctrl;
    void          *d_ctrl;
    bool           ctrl_reg;
    int32_t       *h_tok_ids;       /* [64] */
    int32_t       *d_tok_ids;
    int32_t       *h_top8_ids;      /* [64 * 8] */
    int32_t       *d_top8_ids;
    float         *h_top8_w;        /* [64 * 8] */
    float         *d_top8_w;
    int32_t       *h_exp_tok_idx;   /* [64 * 8] packed CSR token indices per layer */
    int32_t       *d_exp_tok_idx;
    float         *h_exp_tok_w;     /* [64 * 8] packed CSR router weights per layer */
    float         *d_exp_tok_w;
    int32_t       *h_seq_ids;       /* [64] constant identity 0..63 for streamed embd batch */
    int32_t       *d_seq_ids;
    int32_t       *h_pf_top8_ids;   /* [3 * 8] lookahead predicted expert IDs for layer L+1 */
    int32_t       *d_pf_top8_ids;
    float         *h_pf_top8_w;     /* [3 * 8] lookahead predicted weights for layer L+1 */
    float         *d_pf_top8_w;

    /* Zero-RAM token_embd O_DIRECT streaming buffers (~800 KiB total vs ~273-303 MiB table!) */
    void          *h_embd_raw[2];
    void          *d_embd_raw[2];
    bool           embd_raw_reg[2];
    cudaEvent_t    ev_embd[2];
    bool           ev_embd_pending[2];
    int            embd_buf_idx;
    void          *embd_bounce_8k;
    uint32_t       embd_row_bytes;
    int32_t       *embd_cache_id;   /* 2048-entry direct-mapped hot token row cache */
    uint8_t       *embd_cache_data;
    uint64_t       stat_embd_hits;
    uint64_t       stat_embd_misses;
    double         stat_embd_io_s;

    /* Zero-copy logits buffers (1 for mtp=0, 2 for mtp=1, 3 for mtp=2) */
    void          *h_logits_raw[3];
    void          *d_logits_raw[3];
    bool           logits_reg[3];
    float         *h_logits[3];
    float         *d_logits[3];

    /* Sub-block CUDA Graphs for low-overhead decode (B=2/B=3 + MTP head) */
    bool             use_cuda_graphs;
    bool             graph_capture_failed;
    cudaGraphExec_t  g_v_ssm_pre[2][Q4_N_LAYERS][3];
    cudaGraphExec_t  g_v_attn_pre[2][Q4_N_LAYERS];
    cudaGraphExec_t  g_v_attn_post[2][Q4_N_LAYERS];
    cudaGraphExec_t  g_v_la_shexp[2][Q4_N_LAYERS];
    cudaGraphExec_t  g_v_out_head[2];
    cudaGraphExec_t  g_mtp_head;
} Q4Model;

int    q4_model_init(Q4Model *m, const char *model_dir, int max_ctx, int cache_mb,
                     int mtp_draft_k, int prefill_batch, int active_experts, float exp_min_ratio,
                     bool prefer_uring, bool use_slru, bool prewarm, bool stream_embd, int down_bits,
                     uint16_t kv_type);
void   q4_model_free(Q4Model *m);
void   q4_model_reset_state(Q4Model *m);

/* Batched Prefill for 1..max_batch tokens (also keeps blk.40 KV & d_h_pending synced!) */
const float *q4_model_prefill_chunk(Q4Model *m, const int32_t *tokens, int B, bool compute_last_logits);

/* Single-token B=1 forward pass (fast decode / turn-end tokens) */
const float *q4_model_forward_token(Q4Model *m, int32_t token_id, bool compute_logits);

/* Run blk.40 MTP head for 1 token at mtp_pos; saves blk.40 residual to d_h_mtp_chain if save_chain */
const float *q4_model_mtp_step(Q4Model *m, int32_t token_id, const float *d_h_prev,
                               int mtp_pos, bool compute_logits, bool save_chain);

/* Run blk.40 MTP head in batch (B <= max_batch) for prefill / B=2 catch-up (skips LM Head) */
void q4_model_mtp_prefill_chunk(Q4Model *m, const int32_t *tokens, const float *d_h_in_batch,
                                int pos0, int B);

/* Copy d_h_nextn[which] (0, 1, or 2) into d_h_pending on GPU stream */
void q4_model_mtp_set_pending(Q4Model *m, int which);

/* Verify B=2 [tok0, tok1] (mtp=1) or B=3 [tok0, tok1, tok2] (mtp=2) in ONE target pass */
int  q4_model_forward_pair(Q4Model *m, int32_t tok0, int32_t tok1,
                           const float **out_logits0, const float **out_logits1);
int  q4_model_forward_triple(Q4Model *m, int32_t tok0, int32_t tok1, int32_t tok2,
                             const float **out_logits0, const float **out_logits1,
                             const float **out_logits2);

/* Zero-copy 0.000 ms commit/rollback after pair or triple verification (n_drafts_accepted = 0, 1, or 2) */
void q4_model_commit_verify(Q4Model *m, int n_drafts_accepted);

/* Sample next token ID from logits[Q4_VOCAB_SIZE] */
int32_t q4_sample_token(const float *logits, int vocab_size, Q4SampleParams *sp,
                        const int32_t *recent_tokens, int n_recent);

/* Execute one decode step (MTP 0, 1, or 2); emits 0..3 new non-stop tokens */
int q4_model_decode_step(Q4Model *m, int32_t *cur_tok, Q4SampleParams *sp,
                         int32_t *gen_hist, int n_gen, int max_rem_tokens,
                         Q4Telemetry *tel, int32_t out_emitted[3],
                         int *out_n_emitted, bool *out_hit_eos);

/* Print detailed real-time telemetry */
void q4_print_telemetry(const Q4Model *m, const Q4Telemetry *tel);

#endif /* QWEN4_MODEL_H */
