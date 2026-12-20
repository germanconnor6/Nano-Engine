/*
 * qwen4_model.c — Bare-Metal Qwen4-35B-A3B Inference Engine (C11 + CUDA sm_87)
 *                 - Batched Prefill (B <= 1024) with Register-Resident DeltaNet & NVMe Ring
 *                 - INT8 (Q8_0) or FP16 KV Cache + Split-K FlashDecoding up to 65,536 Tokens
 *                 - MTP blk.40 Speculative Decode (--mtp 0|1|2) & Zero-Copy Ping-Pong Rollback
 */

#include "qwen4_model.h"
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

static double q4_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void compute_ple_rows(const Q4FixedHeader *hdr, const int32_t *hist, int pos, uint64_t out_rows[16]) {
    uint64_t ctx[3];
    ctx[0] = (uint64_t)hist[pos];
    bool cut = false;
    for (int s = 1; s < 3; s++) {
        int32_t prev = (cut || pos - s < 0) ? -1 : hist[pos - s];
        if (prev < 0 || (uint32_t)prev == hdr->ple_eos_token_id) {
            cut = true;
            ctx[s] = hdr->ple_eos_token_id;
        } else {
            ctx[s] = (uint64_t)prev;
        }
    }
    for (int n = 2; n <= 3; n++) {
        uint64_t mixed = ctx[0] * hdr->ple_multipliers[0];
        for (int j = 1; j < n; j++) mixed ^= ctx[j] * hdr->ple_multipliers[j];
        int base = (n - 2) * 8;
        for (int g = 0; g < 8; g++) {
            int hi = base + g;
            out_rows[hi] = (mixed % hdr->ple_head_vocab_sizes[hi]) + hdr->ple_head_offsets[hi];
        }
    }
}

static void check_cuda(cudaError_t err, const char *ctx) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA ERROR (%s): %s\n", ctx, cudaGetErrorString(err));
        exit(1);
    }
}

static int prune_top8_weights(const int32_t in_ids[8], const float in_w[8],
                              int max_k, float min_ratio,
                              int32_t out_ids[8], float out_w[8]) {
    if (max_k < 1) max_k = 1;
    if (max_k > Q4_N_EXPERTS_USED) max_k = Q4_N_EXPERTS_USED;
    float thresh = (min_ratio > 0.0001f) ? (in_w[0] * min_ratio) : -1.0f;
    int min_keep = (max_k >= 2) ? 2 : 1;
    int n = 0;
    float sum = 0.0f;
    for (int k = 0; k < max_k; k++) {
        if (k >= min_keep && in_w[k] < thresh) break;
        out_ids[n] = in_ids[k];
        out_w[n]   = in_w[k];
        sum       += in_w[k];
        n++;
    }
    if (n < Q4_N_EXPERTS_USED && sum > 6.103515625e-5f) {
        float inv = 1.0f / sum;
        for (int k = 0; k < n; k++) out_w[k] *= inv;
    }
    return n;
}

/* ============================================================================
 * Lifecycle: Init (with 32K Ctx Auto-RAM Guard) / Reset / Free
 * ============================================================================ */

int q4_model_init(Q4Model *m, const char *model_dir, int max_ctx, int cache_mb,
                  int mtp_draft_k, int prefill_batch, int active_experts, float exp_min_ratio,
                  bool prefer_uring, bool use_slru, bool prewarm, bool stream_embd, int down_bits,
                  uint16_t kv_type) {
    memset(m, 0, sizeof(*m));
    if (max_ctx < 64)               max_ctx = 64;
    if (max_ctx > Q4_MAX_CTX_LIMIT) max_ctx = Q4_MAX_CTX_LIMIT;
    if (mtp_draft_k < 0)            mtp_draft_k = 0;
    if (mtp_draft_k > 2)            mtp_draft_k = 2;
    if (prefill_batch < 1)          prefill_batch = 1;
    if (prefill_batch > Q4_MAX_PREFILL_BATCH) prefill_batch = Q4_MAX_PREFILL_BATCH;
    if (active_experts < 1)         active_experts = 1;
    if (active_experts > Q4_N_EXPERTS_USED) active_experts = Q4_N_EXPERTS_USED;
    if (exp_min_ratio < 0.0f)       exp_min_ratio = 0.0f;
    if (exp_min_ratio > 0.99f)      exp_min_ratio = 0.99f;
    if (kv_type != Q4_TYPE_F16 && kv_type != Q4_TYPE_Q8_0) kv_type = Q4_TYPE_Q8_0;

    m->max_ctx         = max_ctx;
    m->mtp_draft_k     = mtp_draft_k;
    m->kv_type         = kv_type;
    m->active_experts  = active_experts;
    m->exp_min_ratio   = exp_min_ratio;
    m->use_cuda_graphs = true;
    m->lookahead_mode = 2; /* default: full L+1 HC_ffn + router lookahead (overridden via CLI) */
    m->lookahead_max  = 6;
    m->prefill_batch  = prefill_batch;
    m->max_batch      = (prefill_batch < 3) ? 3 : prefill_batch;
    m->micro_batch    = (m->max_batch < Q4_PREFILL_MICRO_BATCH) ? m->max_batch : Q4_PREFILL_MICRO_BATCH;
    m->n_state_slots  = mtp_draft_k + 1; /* 1, 2, or 3 */
    m->active_slot    = 0;

    bool load_mtp = (mtp_draft_k > 0);
    if (q4_weights_load(&m->weights, model_dir, load_mtp, stream_embd) != 0) return -1;
    if (load_mtp && !m->weights.mtp_loaded) {
        fprintf(stderr, "[Model] WARNING: MTP weights missing; forcing --mtp 0.\n");
        m->mtp_draft_k   = 0;
        m->n_state_slots = 1;
        load_mtp = false;
    }
    if (q4_tokenizer_init(&m->tok, m->weights.tok_blob, (size_t)m->weights.fhdr.tok_bytes) != 0) return -1;

    /* Auto-RAM safety guard (< 6.2 GiB total system RAM on 8 GB Jetson Orin Nano!) */
    size_t kv_vec_bytes   = (kv_type == Q4_TYPE_Q8_0) ? Q4_KV_Q8_VEC_BYTES : Q4_KV_F16_VEC_BYTES;
    size_t kv_layer_bytes = (size_t)max_ctx * Q4_N_KV_HEADS * kv_vec_bytes;
    size_t ssm_s_bytes    = (size_t)Q4_SSM_N_V_HEADS * Q4_SSM_STATE_DIM * Q4_SSM_STATE_DIM * sizeof(float);
    size_t ssm_c_bytes    = (size_t)(Q4_SSM_CONV_K - 1) * Q4_SSM_CONV_DIM * sizeof(float);
    double kv_mb  = (double)(2 * (Q4_N_ATTN_LAYERS + (load_mtp ? 1 : 0)) * kv_layer_bytes) / (1024.0 * 1024.0);
    double ssm_mb = (double)(m->n_state_slots * (Q4_N_SSM_LAYERS * (ssm_s_bytes + ssm_c_bytes) + 9 * Q4_HC_DIM * 4)) / (1024.0 * 1024.0);
    double main_mb = (double)(m->weights.main_slab_bytes + m->weights.mtp_slab_bytes) / (1024.0 * 1024.0);
    double mtp_pool_mb = (load_mtp && m->weights.max_mtp_exp_bytes > m->weights.max_main_exp_bytes)
                       ? ((double)Q4_MTP_DEDICATED_SLOTS * (double)m->weights.max_mtp_exp_bytes / (1024.0 * 1024.0))
                       : 0.0;
    /* Exact activation + PLE + embd + Split-K scratch budget */
    double full_act_mb  = (double)m->max_batch * (double)(Q4_HC_DIM + 2 * Q4_D_MODEL + 260 + Q4_D_FF_EXP + Q4_N_EXPERTS + 1) * 4.0 / (1024.0 * 1024.0);
    double micro_act_mb = (double)m->micro_batch * ((double)(2 * Q4_HC_DIM) * 4.0 + 131072.0) / (1024.0 * 1024.0);
    double aux_io_mb    = (double)m->max_batch * (2048.0 + 2.0 * 1152.0 + 160.0) / (1024.0 * 1024.0) + 5.0;
    double scratch_rt_mb = 185.0 + mtp_pool_mb + full_act_mb + micro_act_mb + aux_io_mb;
    int fixed_est_mb = (int)(main_mb + kv_mb + ssm_mb + scratch_rt_mb);
    const int safe_proc_budget_mb = 5620; /* ~5.49 GiB process + ~0.55 GiB OS <= 6.05 GiB < 6.2 GiB */
    if (cache_mb <= 0) {
        cache_mb = safe_proc_budget_mb - fixed_est_mb;
        if (cache_mb < 256) cache_mb = 256;
        printf("[Model] RAM Auto-Cache: assigning %d MiB for experts (fixed_est=%d MiB, ctx=%d, kv=%s, batch=%d, stream_embd=%s)\n",
               cache_mb, fixed_est_mb, max_ctx, kv_type == Q4_TYPE_Q8_0 ? "q8" : "fp16",
               m->max_batch, stream_embd ? "ON" : "OFF");
    } else if (fixed_est_mb + cache_mb > safe_proc_budget_mb) {
        int clamped = safe_proc_budget_mb - fixed_est_mb;
        if (clamped < 256) clamped = 256;
        printf("[Model] RAM Guard: auto-capping LRU cache %d MiB -> %d MiB for ctx=%d (keeps Sys RAM < 6.2 GiB)\n",
               cache_mb, clamped, max_ctx);
        cache_mb = clamped;
    }

    if (q4_nvme_init(&m->nvme, &m->weights, cache_mb, prefer_uring, down_bits, m->max_batch) != 0) return -1;

    char profile_path[512];
    snprintf(profile_path, sizeof(profile_path), "%s/expert-profile.bin", model_dir);
    q4_nvme_attach_profile(&m->nvme, profile_path, use_slru, prewarm, load_mtp);

    m->token_history = (int32_t *)calloc((size_t)max_ctx, sizeof(int32_t));
    if (!m->token_history) return -1;

    check_cuda(cudaStreamCreateWithFlags(&m->stream, cudaStreamNonBlocking), "stream");
    check_cuda(cudaEventCreateWithFlags(&m->ev_router, cudaEventDisableTiming), "ev_router");
    check_cuda(cudaEventCreateWithFlags(&m->ev_pf_router, cudaEventDisableTiming), "ev_pf_router");

    /* Allocate 10 Full-Attention KV caches (+ 1 MTP KV cache if enabled) + 1.51 MiB Split-K scratch */
    for (int i = 0; i < Q4_N_ATTN_LAYERS; i++) {
        check_cuda(cudaMalloc(&m->d_k_cache[i], kv_layer_bytes), "k_cache");
        check_cuda(cudaMalloc(&m->d_v_cache[i], kv_layer_bytes), "v_cache");
    }
    if (load_mtp) {
        check_cuda(cudaMalloc(&m->d_k_cache_mtp, kv_layer_bytes), "k_cache_mtp");
        check_cuda(cudaMalloc(&m->d_v_cache_mtp, kv_layer_bytes), "v_cache_mtp");
    }
    size_t split_floats = (size_t)Q4_KV_MAX_SPLITS * 3ULL * Q4_N_HEADS * (2ULL + Q4_HEAD_DIM);
    check_cuda(cudaMalloc((void **)&m->d_attn_split, split_floats * sizeof(float)), "attn_split");

    /* Allocate 1, 2, or 3 ping-pong slots for 30 DeltaNet states + L1 PLE history */
    for (int sl = 0; sl < m->n_state_slots; sl++) {
        for (int i = 0; i < Q4_N_SSM_LAYERS; i++) {
            check_cuda(cudaMalloc((void **)&m->d_ssm_state[sl][i], ssm_s_bytes), "ssm_state");
            check_cuda(cudaMalloc((void **)&m->d_ssm_conv[sl][i],  ssm_c_bytes), "ssm_conv");
        }
        check_cuda(cudaMalloc((void **)&m->d_ple_hist[sl], 9 * Q4_HC_DIM * sizeof(float)), "ple_hist");
    }

    /* Full-batch [B, dim] buffers (26 MiB @ B=512) + Micro-batch [Mb<=128] aliased union (24 MiB) */
    size_t B  = (size_t)m->max_batch;
    size_t Mb = (size_t)m->micro_batch;
    check_cuda(cudaMalloc((void **)&m->d_res_hc,        B  * Q4_HC_DIM * sizeof(float)), "res_hc");
    check_cuda(cudaMalloc((void **)&m->d_cur,           B  * Q4_D_MODEL * sizeof(float)), "cur");
    check_cuda(cudaMalloc((void **)&m->d_ffn_out,       B  * Q4_D_MODEL * sizeof(float)), "ffn_out");
    check_cuda(cudaMalloc((void **)&m->d_lo_inj,        B  * (Q4_HC_LOW_RANK + Q4_HC_COUNT) * sizeof(float)), "lo_inj");
    check_cuda(cudaMalloc((void **)&m->d_ffn_mid,       B  * Q4_D_FF_EXP * sizeof(float)), "ffn_mid");
    check_cuda(cudaMalloc((void **)&m->d_router_logits, B  * Q4_N_EXPERTS * sizeof(float)), "router");
    check_cuda(cudaMalloc((void **)&m->d_shexp_gate,    B  * sizeof(float)), "shexp_gate");
    m->d_embd      = m->d_ffn_out; /* disjoint lifetime: embd -> hc_init before any block/ffn_out */
    m->d_block_out = m->d_ffn_out; /* disjoint lifetime: Sub-block A vs Sub-block B */

    check_cuda(cudaMalloc((void **)&m->d_xn,            Mb * Q4_HC_DIM * sizeof(float)), "xn");
    check_cuda(cudaMalloc((void **)&m->d_hc_gate,       Mb * Q4_HC_DIM * sizeof(float)), "hc_gate");
    check_cuda(cudaMalloc(&m->d_micro_union,            Mb * 131072ULL), "micro_union");
    uint8_t *ub = (uint8_t *)m->d_micro_union;
    /* SSM view inside d_micro_union (14.03 MiB <= 16 MiB @ Mb=128) */
    m->d_qkvz     = (float *)(ub + 0);
    m->d_qkv_out  = (float *)(ub + Mb * 12288ULL * 4ULL);
    m->d_ssm_out  = (float *)(ub + Mb * 20480ULL * 4ULL);
    m->d_ssm_norm = (float *)(ub + Mb * 24576ULL * 4ULL);
    m->d_ba       = (float *)(ub + Mb * 28672ULL * 4ULL);
    /* Attn + PLE view inside d_micro_union (10.5 MiB <= 16 MiB @ Mb=128) */
    m->d_qfull     = (float *)(ub + 0);
    m->d_ple_emb   = (float *)(ub + Mb *  8192ULL * 4ULL); /* disjoint from d_qfull during PLE! */
    m->d_k         = (float *)(ub + Mb *  8192ULL * 4ULL);
    m->d_v         = (float *)(ub + Mb *  8704ULL * 4ULL);
    m->d_q_rot     = (float *)(ub + Mb *  9216ULL * 4ULL);
    m->d_attn_gate = (float *)(ub + Mb * 13312ULL * 4ULL);
    m->d_attn_cat  = (float *)(ub + Mb * 17408ULL * 4ULL);
    /* MTP EH-prep view inside d_micro_union (8.0 MiB <= 16 MiB @ Mb=128) */
    m->d_eh_in     = (float *)(ub + 0);

    check_cuda(cudaMalloc((void **)&m->d_pf_lo_inj,     3 * (Q4_HC_LOW_RANK + Q4_HC_COUNT) * sizeof(float)), "pf_lo_inj");
    check_cuda(cudaMalloc((void **)&m->d_pf_cur,        3 * Q4_D_MODEL * sizeof(float)), "pf_cur");

    if (load_mtp) {
        check_cuda(cudaMalloc((void **)&m->d_res_hc_mtp,  3 * Q4_HC_DIM * sizeof(float)), "res_hc_mtp");
        check_cuda(cudaMalloc((void **)&m->d_h_mtp_in,    3 * Q4_HC_DIM * sizeof(float)), "h_mtp_in");
        check_cuda(cudaMalloc((void **)&m->d_h_pending,   Q4_HC_DIM * sizeof(float)), "h_pending");
        check_cuda(cudaMalloc((void **)&m->d_h_mtp_chain, Q4_HC_DIM * sizeof(float)), "h_mtp_chain");
        for (int k = 0; k < 3; k++) {
            check_cuda(cudaMalloc((void **)&m->d_h_nextn[k], Q4_HC_DIM * sizeof(float)), "h_nextn");
        }
    }

    m->h_ple_rows_tmp = (uint64_t *)malloc(B * Q4_PLE_N_HEADS * sizeof(uint64_t));
    m->h_pruned_ids   = (int32_t  *)malloc(B * Q4_N_EXPERTS_USED * sizeof(int32_t));
    m->h_pruned_w     = (float    *)malloc(B * Q4_N_EXPERTS_USED * sizeof(float));
    m->h_pruned_n     = (int      *)malloc(B * sizeof(int));
    if (!m->h_ple_rows_tmp || !m->h_pruned_ids || !m->h_pruned_w || !m->h_pruned_n) return -1;

    /* Dynamic zero-copy control slab sized for B <= 1024 (~72 KiB @ B=512, ~144 KiB @ B=1024) */
    size_t off_tok  = 0;
    size_t off_t8i  = (size_t)q4_align_up(off_tok + B * sizeof(int32_t), 256ULL);
    size_t off_t8w  = (size_t)q4_align_up(off_t8i + B * Q4_N_EXPERTS_USED * sizeof(int32_t), 256ULL);
    size_t off_ei   = (size_t)q4_align_up(off_t8w + B * Q4_N_EXPERTS_USED * sizeof(float), 256ULL);
    size_t off_ew   = (size_t)q4_align_up(off_ei  + B * Q4_N_EXPERTS_USED * sizeof(int32_t), 256ULL);
    size_t off_seq  = (size_t)q4_align_up(off_ew  + B * Q4_N_EXPERTS_USED * sizeof(float), 256ULL);
    size_t off_pfi  = (size_t)q4_align_up(off_seq + B * sizeof(int32_t), 256ULL);
    size_t off_pfw  = (size_t)q4_align_up(off_pfi + 3 * Q4_N_EXPERTS_USED * sizeof(int32_t), 256ULL);
    size_t ctrl_sz  = (size_t)q4_align_up(off_pfw + 3 * Q4_N_EXPERTS_USED * sizeof(float), Q4_PAGE_SIZE);
    if (q4_alloc_zerocopy(ctrl_sz, &m->h_ctrl, &m->d_ctrl, &m->ctrl_reg) != 0) return -1;
    uint8_t *hc = (uint8_t *)m->h_ctrl;
    uint8_t *dc = (uint8_t *)m->d_ctrl;
    m->h_tok_ids     = (int32_t *)(hc + off_tok); m->d_tok_ids     = (int32_t *)(dc + off_tok);
    m->h_top8_ids    = (int32_t *)(hc + off_t8i); m->d_top8_ids    = (int32_t *)(dc + off_t8i);
    m->h_top8_w      = (float   *)(hc + off_t8w); m->d_top8_w      = (float   *)(dc + off_t8w);
    m->h_exp_tok_idx = (int32_t *)(hc + off_ei);  m->d_exp_tok_idx = (int32_t *)(dc + off_ei);
    m->h_exp_tok_w   = (float   *)(hc + off_ew);  m->d_exp_tok_w   = (float   *)(dc + off_ew);
    m->h_seq_ids     = (int32_t *)(hc + off_seq); m->d_seq_ids     = (int32_t *)(dc + off_seq);
    m->h_pf_top8_ids = (int32_t *)(hc + off_pfi); m->d_pf_top8_ids = (int32_t *)(dc + off_pfi);
    m->h_pf_top8_w   = (float   *)(hc + off_pfw); m->d_pf_top8_w   = (float   *)(dc + off_pfw);
    for (int i = 0; i < m->max_batch; i++) m->h_seq_ids[i] = i;

    if (m->weights.stream_token_embd) {
        uint32_t bs = 0, ts = 0;
        q4_type_block_info(m->weights.token_embd.type, &bs, &ts);
        m->embd_row_bytes = (bs > 0) ? ((Q4_D_MODEL / bs) * ts) : 0U;
        if (m->embd_row_bytes == 0 || m->embd_row_bytes > Q4_PAGE_SIZE) {
            fprintf(stderr, "FATAL: unsupported streamed token_embd row_bytes=%u (type=%u)\n",
                    m->embd_row_bytes, m->weights.token_embd.type);
            return -1;
        }
        size_t raw_bytes = (size_t)m->max_batch * (size_t)m->embd_row_bytes;
        for (int b = 0; b < 2; b++) {
            if (q4_alloc_zerocopy(raw_bytes, &m->h_embd_raw[b], &m->d_embd_raw[b], &m->embd_raw_reg[b]) != 0) return -1;
            check_cuda(cudaEventCreateWithFlags(&m->ev_embd[b], cudaEventDisableTiming), "ev_embd");
            m->ev_embd_pending[b] = false;
        }
        m->embd_buf_idx = 0;
        if (posix_memalign(&m->embd_bounce_8k, (size_t)Q4_PAGE_SIZE, (size_t)(2 * Q4_PAGE_SIZE)) != 0) return -1;
        m->embd_cache_id   = (int32_t *)malloc(2048 * sizeof(int32_t));
        m->embd_cache_data = (uint8_t *)malloc(2048 * (size_t)m->embd_row_bytes);
        if (!m->embd_cache_id || !m->embd_cache_data) return -1;
        for (int i = 0; i < 2048; i++) m->embd_cache_id[i] = -1;
        printf("[Model] Zero-RAM token_embd Streaming: ON (%s, %u B/row, 2048-row mini-cache=%.1f MiB, freed %.1f MiB RAM!)\n",
               q4_type_name(m->weights.token_embd.type), m->embd_row_bytes,
               2048.0 * (double)m->embd_row_bytes / (1024.0 * 1024.0),
               (double)m->weights.fhdr.tok_embd_nbytes / (1024.0 * 1024.0));
    }

    /* Zero-copy logits buffers (1, 2, or 3) */
    for (int k = 0; k < m->n_state_slots; k++) {
        if (q4_alloc_zerocopy((size_t)Q4_VOCAB_SIZE * sizeof(float),
                              &m->h_logits_raw[k], &m->d_logits_raw[k], &m->logits_reg[k]) != 0) return -1;
        m->h_logits[k] = (float *)m->h_logits_raw[k];
        m->d_logits[k] = (float *)m->d_logits_raw[k];
    }

    q4_model_reset_state(m);

    const char *mtp_str = (m->mtp_draft_k == 0) ? "OFF"
                        : (m->mtp_draft_k == 1) ? "ON (K=1, B=2 verify, 0ms rollback)"
                                                : "ON (K=2 chained, B=3 verify, 0ms rollback)";
    printf("[Model] Qwen4-35B-A3B ready | ctx=%d | kv=%s | batch=%d | exp=%d (min_ratio=%.2f) | MTP=%s | KV=%.1f MiB | DeltaNet+PLE=%.1f MiB\n",
           max_ctx, kv_type == Q4_TYPE_Q8_0 ? "q8" : "fp16",
           prefill_batch, m->active_experts, m->exp_min_ratio, mtp_str, kv_mb, ssm_mb);
    return 0;
}

void q4_model_reset_state(Q4Model *m) {
    m->cur_pos     = 0;
    m->active_slot = 0;
    size_t ssm_s_bytes = (size_t)Q4_SSM_N_V_HEADS * Q4_SSM_STATE_DIM * Q4_SSM_STATE_DIM * sizeof(float);
    size_t ssm_c_bytes = (size_t)(Q4_SSM_CONV_K - 1) * Q4_SSM_CONV_DIM * sizeof(float);
    for (int sl = 0; sl < m->n_state_slots; sl++) {
        for (int i = 0; i < Q4_N_SSM_LAYERS; i++) {
            cudaMemsetAsync(m->d_ssm_state[sl][i], 0, ssm_s_bytes, m->stream);
            cudaMemsetAsync(m->d_ssm_conv[sl][i],  0, ssm_c_bytes, m->stream);
        }
        cudaMemsetAsync(m->d_ple_hist[sl], 0, 9 * Q4_HC_DIM * sizeof(float), m->stream);
    }
    if (m->mtp_draft_k > 0) {
        cudaMemsetAsync(m->d_h_pending, 0, Q4_HC_DIM * sizeof(float), m->stream);
    }
    cudaStreamSynchronize(m->stream);
}

void q4_model_free(Q4Model *m) {
    if (!m) return;
    cudaDeviceSynchronize();
    for (int i = 0; i < Q4_N_ATTN_LAYERS; i++) {
        cudaFree(m->d_k_cache[i]);
        cudaFree(m->d_v_cache[i]);
    }
    if (m->d_k_cache_mtp) cudaFree(m->d_k_cache_mtp);
    if (m->d_v_cache_mtp) cudaFree(m->d_v_cache_mtp);
    if (m->d_attn_split)  cudaFree(m->d_attn_split);

    for (int sl = 0; sl < m->n_state_slots; sl++) {
        for (int i = 0; i < Q4_N_SSM_LAYERS; i++) {
            cudaFree(m->d_ssm_state[sl][i]);
            cudaFree(m->d_ssm_conv[sl][i]);
        }
        cudaFree(m->d_ple_hist[sl]);
    }
    cudaFree(m->d_res_hc); cudaFree(m->d_cur); cudaFree(m->d_ffn_out);
    cudaFree(m->d_lo_inj); cudaFree(m->d_ffn_mid); cudaFree(m->d_router_logits);
    cudaFree(m->d_shexp_gate); cudaFree(m->d_xn); cudaFree(m->d_hc_gate);
    cudaFree(m->d_micro_union);
    cudaFree(m->d_pf_lo_inj); cudaFree(m->d_pf_cur);

    if (m->mtp_draft_k > 0) {
        cudaFree(m->d_res_hc_mtp); cudaFree(m->d_h_mtp_in);
        cudaFree(m->d_h_pending); cudaFree(m->d_h_mtp_chain);
        for (int k = 0; k < 3; k++) cudaFree(m->d_h_nextn[k]);
    }
    free(m->h_ple_rows_tmp);
    free(m->h_pruned_ids);
    free(m->h_pruned_w);
    free(m->h_pruned_n);

    q4_free_zerocopy(m->h_ctrl, m->ctrl_reg);
    for (int b = 0; b < 2; b++) {
        if (m->h_embd_raw[b]) {
            q4_free_zerocopy(m->h_embd_raw[b], m->embd_raw_reg[b]);
            cudaEventDestroy(m->ev_embd[b]);
        }
    }
    free(m->embd_bounce_8k);
    free(m->embd_cache_id);
    free(m->embd_cache_data);
    for (int k = 0; k < m->n_state_slots; k++) {
        q4_free_zerocopy(m->h_logits_raw[k], m->logits_reg[k]);
    }
    for (int ni = 0; ni < 2; ni++) {
        for (int l = 0; l < Q4_N_LAYERS; l++) {
            for (int s = 0; s < 3; s++) {
                if (m->g_v_ssm_pre[ni][l][s]) cudaGraphExecDestroy(m->g_v_ssm_pre[ni][l][s]);
            }
            if (m->g_v_attn_pre[ni][l])  cudaGraphExecDestroy(m->g_v_attn_pre[ni][l]);
            if (m->g_v_attn_post[ni][l]) cudaGraphExecDestroy(m->g_v_attn_post[ni][l]);
            if (m->g_v_la_shexp[ni][l])  cudaGraphExecDestroy(m->g_v_la_shexp[ni][l]);
        }
        if (m->g_v_out_head[ni]) cudaGraphExecDestroy(m->g_v_out_head[ni]);
    }
    if (m->g_mtp_head) cudaGraphExecDestroy(m->g_mtp_head);
    cudaEventDestroy(m->ev_router);
    cudaEventDestroy(m->ev_pf_router);
    cudaStreamDestroy(m->stream);

    free(m->token_history);
    q4_nvme_free(&m->nvme);
    q4_tokenizer_free(&m->tok);
    q4_weights_free(&m->weights);
    memset(m, 0, sizeof(*m));
}

/* ============================================================================
 * Helper: Unified Embedding Fetch (Zero-RAM O_DIRECT Streaming or In-RAM Slab)
 * ============================================================================ */

static void fetch_dequant_embd(Q4Model *m, const int32_t *toks, int B, float *d_out, cudaStream_t st) {
    if (!m->weights.stream_token_embd) {
        if (B == 1) {
            q4_cuda_dequant_embd_row(m->weights.token_embd.ptr, m->weights.token_embd.type,
                                     toks[0], d_out, Q4_D_MODEL, st);
        } else {
            memcpy(m->h_tok_ids, toks, (size_t)B * sizeof(int32_t));
            q4_cuda_dequant_embd_batch(m->weights.token_embd.ptr, m->weights.token_embd.type,
                                       m->d_tok_ids, d_out, B, Q4_D_MODEL, st);
        }
        return;
    }

    int bi = m->embd_buf_idx;
    m->embd_buf_idx ^= 1;
    if (m->ev_embd_pending[bi]) {
        cudaEventSynchronize(m->ev_embd[bi]);
        m->ev_embd_pending[bi] = false;
    }

    const uint32_t rb = m->embd_row_bytes;
    uint8_t *dst_base = (uint8_t *)m->h_embd_raw[bi];
    for (int t = 0; t < B; t++) {
        int32_t tid = toks[t];
        uint32_t cidx = ((uint32_t)tid * 2654435761U) >> 21; /* 11-bit Knuth hash -> 0..2047 */
        uint8_t *dst_row = dst_base + (size_t)t * rb;
        if (m->embd_cache_id[cidx] == tid) {
            memcpy(dst_row, m->embd_cache_data + (size_t)cidx * rb, rb);
            m->stat_embd_hits++;
        } else {
            double t0 = q4_now_sec();
            if (q4_read_embd_row_direct(&m->weights, tid, dst_row, rb, m->embd_bounce_8k) != 0) {
                fprintf(stderr, "FATAL: O_DIRECT token_embd read failed for token %d\n", tid);
                exit(1);
            }
            m->stat_embd_io_s += (q4_now_sec() - t0);
            m->stat_embd_misses++;
            m->embd_cache_id[cidx] = tid;
            memcpy(m->embd_cache_data + (size_t)cidx * rb, dst_row, rb);
        }
    }

    if (B == 1) {
        q4_cuda_dequant_embd_row(m->d_embd_raw[bi], m->weights.token_embd.type, 0, d_out, Q4_D_MODEL, st);
    } else {
        q4_cuda_dequant_embd_batch(m->d_embd_raw[bi], m->weights.token_embd.type, m->d_seq_ids, d_out, B, Q4_D_MODEL, st);
    }
    cudaEventRecord(m->ev_embd[bi], st);
    m->ev_embd_pending[bi] = true;
}

/* ============================================================================
 * Helpers: Unified LM Head (Standard Q6_K or TernaryNet Split U81_1 + U27_1)
 * ============================================================================ */

static void run_lm_head_b1(Q4Model *m, const float *d_x, float *d_y, cudaStream_t st) {
    if (m->weights.has_split_output) {
        q4_cuda_split_lm_head_b1(m->weights.output_hi.ptr, (int)m->weights.output_hi.dims[1],
                                 m->weights.output_lo.ptr, (int)m->weights.output_lo.dims[1],
                                 (const int32_t *)m->weights.output_fwd_perm.ptr,
                                 d_x, d_y, Q4_D_MODEL, st);
    } else {
        q4_cuda_gemv(m->weights.output.ptr, m->weights.output.type,
                     d_x, d_y, Q4_VOCAB_SIZE, Q4_D_MODEL, 1.0f, st);
    }
}

static void run_lm_head_b2(Q4Model *m, const float *d_x0, const float *d_x1,
                           float *d_y0, float *d_y1, cudaStream_t st) {
    if (m->weights.has_split_output) {
        q4_cuda_split_lm_head_b2(m->weights.output_hi.ptr, (int)m->weights.output_hi.dims[1],
                                 m->weights.output_lo.ptr, (int)m->weights.output_lo.dims[1],
                                 (const int32_t *)m->weights.output_fwd_perm.ptr,
                                 d_x0, d_x1, d_y0, d_y1, Q4_D_MODEL, st);
    } else {
        q4_cuda_gemv_b2(m->weights.output.ptr, m->weights.output.type,
                        d_x0, d_x1, d_y0, d_y1, Q4_VOCAB_SIZE, Q4_D_MODEL, 1.0f, st);
    }
}

static void run_lm_head_b3(Q4Model *m, const float *d_x0, const float *d_x1, const float *d_x2,
                           float *d_y0, float *d_y1, float *d_y2, cudaStream_t st) {
    if (m->weights.has_split_output) {
        q4_cuda_split_lm_head_b3(m->weights.output_hi.ptr, (int)m->weights.output_hi.dims[1],
                                 m->weights.output_lo.ptr, (int)m->weights.output_lo.dims[1],
                                 (const int32_t *)m->weights.output_fwd_perm.ptr,
                                 d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, Q4_D_MODEL, st);
    } else {
        q4_cuda_gemv_b3(m->weights.output.ptr, m->weights.output.type,
                        d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, Q4_VOCAB_SIZE, Q4_D_MODEL, 1.0f, st);
    }
}

/* ============================================================================
 * Helpers: Single-Token Sequence Mixer & MoE FFN (used by B=1 & MTP single step)
 * ============================================================================ */

static void run_subblock_a_b1(Q4Model *m, int l, const Q4LayerWeights *L,
                              float *d_res, int pos, int s_in, int s_out,
                              void *d_kc_override, void *d_vc_override) {
    cudaStream_t st = m->stream;
    const bool hd = (m->weights.has_hadamard && l < Q4_N_LAYERS);

    q4_cuda_hc_grouped_rmsnorm(d_res, (const float *)L->hc_attn_norm.ptr, m->d_xn, Q4_RMS_EPS, st);
    q4_cuda_gemv(L->hc_attn_down_inject.ptr, L->hc_attn_down_inject.type, m->d_xn, m->d_lo_inj, 260, Q4_HC_DIM, 0.25f, st);
    q4_cuda_silu_inplace(m->d_lo_inj, Q4_HC_LOW_RANK, st);
    if (hd) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, 1, st);
    q4_cuda_gemv(L->hc_attn_up.ptr, L->hc_attn_up.type, m->d_lo_inj, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, st);
    q4_cuda_hc_pre_gated_mean(m->d_xn, m->d_hc_gate, m->d_cur, st);
    if (hd) q4_cuda_hadamard_strided(m->d_cur, m->d_cur, m->weights.d_hdmd_2048, Q4_D_MODEL, Q4_D_MODEL, 1024, 1, st);

    if (L->is_recurrent && !d_kc_override) {
        int sidx = q4_ssm_index(l);
        if (sidx < 0 || sidx >= Q4_N_SSM_LAYERS) return;
        q4_cuda_gemv(L->attn_qkv_gate.ptr,  L->attn_qkv_gate.type,  m->d_cur, m->d_qkvz, 12288, Q4_D_MODEL, 1.0f, st);
        q4_cuda_gemv(L->ssm_beta_alpha.ptr, L->ssm_beta_alpha.type, m->d_cur, m->d_ba,   64,    Q4_D_MODEL, 1.0f, st);
        q4_cuda_ssm_conv_silu_io(m->d_qkvz, m->d_ssm_conv[s_in][sidx], m->d_ssm_conv[s_out][sidx],
                                 (const float *)L->ssm_conv1d.ptr, m->d_qkv_out, st);
        q4_cuda_ssm_l2_norm_qk(m->d_qkv_out, Q4_RMS_EPS, st);
        q4_cuda_ssm_deltanet_step_io(m->d_qkv_out, m->d_ba, (const float *)L->ssm_dt_bias.ptr,
                                     (const float *)L->ssm_a.ptr,
                                     m->d_ssm_state[s_in][sidx], m->d_ssm_state[s_out][sidx],
                                     m->d_ssm_out, st);
        q4_cuda_ssm_gated_rmsnorm(m->d_ssm_out, m->d_qkvz + Q4_SSM_CONV_DIM, (const float *)L->ssm_norm.ptr,
                                  m->d_ssm_norm, Q4_RMS_EPS, st);
        if (hd) q4_cuda_hadamard_strided(m->d_ssm_norm, m->d_ssm_norm, m->weights.d_hdmd_4096, Q4_SSM_INNER_DIM, Q4_SSM_INNER_DIM, 1024, 1, st);
        q4_cuda_gemv(L->ssm_out.ptr, L->ssm_out.type, m->d_ssm_norm, m->d_block_out, Q4_D_MODEL, Q4_SSM_INNER_DIM, 1.0f, st);
    } else {
        void *kc = d_kc_override;
        void *vc = d_vc_override;
        if (!kc || !vc) {
            int aidx = q4_full_attn_index(l);
            if (aidx < 0 || aidx >= Q4_N_ATTN_LAYERS) return;
            kc = m->d_k_cache[aidx];
            vc = m->d_v_cache[aidx];
        }
        q4_cuda_gemv(L->attn_q.ptr, L->attn_q.type, m->d_cur, m->d_qfull, 8192, Q4_D_MODEL, 1.0f, st);
        q4_cuda_gemv(L->attn_k.ptr, L->attn_k.type, m->d_cur, m->d_k,     512,  Q4_D_MODEL, 1.0f, st);
        q4_cuda_gemv(L->attn_v.ptr, L->attn_v.type, m->d_cur, m->d_v,     512,  Q4_D_MODEL, 1.0f, st);
        q4_cuda_attn_prep_rope_kv(m->d_qfull, m->d_k, m->d_v,
                                  (const float *)L->attn_q_norm.ptr, (const float *)L->attn_k_norm.ptr,
                                  m->d_q_rot, m->d_attn_gate, kc, vc, m->kv_type, pos, Q4_RMS_EPS, st);
        q4_cuda_gqa_decode_gated(m->d_q_rot, kc, vc, m->kv_type, m->d_attn_gate, m->d_attn_cat, m->d_attn_split, pos + 1, st);
        if (hd) q4_cuda_hadamard_strided(m->d_attn_cat, m->d_attn_cat, m->weights.d_hdmd_4096, 4096, 4096, 1024, 1, st);
        q4_cuda_gemv(L->attn_output.ptr, L->attn_output.type, m->d_attn_cat, m->d_block_out, Q4_D_MODEL, 4096, 1.0f, st);
    }
    q4_cuda_hc_combine(d_res, m->d_block_out, m->d_lo_inj + Q4_HC_LOW_RANK, st);
}

static void run_subblock_b_b1(Q4Model *m, int l, const Q4LayerWeights *L, float *d_res) {
    cudaStream_t st = m->stream;
    const bool hd = (m->weights.has_hadamard && l < Q4_N_LAYERS);

    q4_cuda_hc_grouped_rmsnorm(d_res, (const float *)L->hc_ffn_norm.ptr, m->d_xn, Q4_RMS_EPS, st);
    q4_cuda_gemv(L->hc_ffn_down_inject.ptr, L->hc_ffn_down_inject.type, m->d_xn, m->d_lo_inj, 260, Q4_HC_DIM, 0.25f, st);
    q4_cuda_silu_inplace(m->d_lo_inj, Q4_HC_LOW_RANK, st);
    if (hd) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, 1, st);
    q4_cuda_gemv(L->hc_ffn_up.ptr, L->hc_ffn_up.type, m->d_lo_inj, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, st);
    q4_cuda_hc_pre_gated_mean(m->d_xn, m->d_hc_gate, m->d_cur, st);

    /* Router and Shared Expert Gate read UNROTATED d_cur */
    q4_cuda_gemv(L->ffn_gate_inp.ptr, L->ffn_gate_inp.type, m->d_cur, m->d_router_logits, Q4_N_EXPERTS, Q4_D_MODEL, 1.0f, st);
    q4_cuda_router_top8(m->d_router_logits, m->d_top8_ids, m->d_top8_w, st);
    /* Fire ev_router IMMEDIATELY so Layer L's real NVMe misses launch with ZERO delay! */
    cudaEventRecord(m->ev_router, st);

    /* Inter-layer lookahead for L+1 runs AFTER ev_router (100% overlapped with Layer L's NVMe misses!) */
    const bool do_la = (m->lookahead_mode > 0 && l + 1 < Q4_N_LAYERS);
    if (do_la) {
        const Q4LayerWeights *Ln = &m->weights.layers[l + 1];
        if (m->lookahead_mode == 1) {
            q4_cuda_gemv(Ln->ffn_gate_inp.ptr, Ln->ffn_gate_inp.type, m->d_cur, m->d_router_logits, Q4_N_EXPERTS, Q4_D_MODEL, 1.0f, st);
        } else {
            q4_cuda_hc_grouped_rmsnorm(d_res, (const float *)Ln->hc_ffn_norm.ptr, m->d_xn, Q4_RMS_EPS, st);
            q4_cuda_gemv(Ln->hc_ffn_down_inject.ptr, Ln->hc_ffn_down_inject.type, m->d_xn, m->d_pf_lo_inj, 260, Q4_HC_DIM, 0.25f, st);
            q4_cuda_silu_inplace(m->d_pf_lo_inj, Q4_HC_LOW_RANK, st);
            if (hd) q4_cuda_hadamard_strided(m->d_pf_lo_inj, m->d_pf_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, 1, st);
            q4_cuda_gemv(Ln->hc_ffn_up.ptr, Ln->hc_ffn_up.type, m->d_pf_lo_inj, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, st);
            q4_cuda_hc_pre_gated_mean(m->d_xn, m->d_hc_gate, m->d_pf_cur, st);
            q4_cuda_gemv(Ln->ffn_gate_inp.ptr, Ln->ffn_gate_inp.type, m->d_pf_cur, m->d_router_logits, Q4_N_EXPERTS, Q4_D_MODEL, 1.0f, st);
        }
        q4_cuda_router_top8(m->d_router_logits, m->d_pf_top8_ids, m->d_pf_top8_w, st);
        cudaEventRecord(m->ev_pf_router, st);
    }

    q4_cuda_shexp_gate((const float *)L->ffn_gate_inp_shexp.ptr, m->d_cur, m->d_shexp_gate, st);
    if (hd) q4_cuda_hadamard_strided(m->d_cur, m->d_cur, m->weights.d_hdmd_2048, Q4_D_MODEL, Q4_D_MODEL, 512, 1, st);

    q4_cuda_expert_gate_up_swiglu(L->ffn_gate_shexp.ptr, L->ffn_up_shexp.ptr, L->ffn_gate_shexp.type,
                                  m->d_cur, m->d_ffn_mid, Q4_D_FF_SHEXP, Q4_D_MODEL, st);
    if (hd) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, m->weights.d_hdmd_512, Q4_D_FF_SHEXP, Q4_D_FF_SHEXP, 512, 1, st);
    q4_cuda_expert_down_accum(L->ffn_down_shexp.ptr, L->ffn_down_shexp.type,
                              m->d_ffn_mid, m->d_ffn_out, 1.0f, m->d_shexp_gate, Q4_D_MODEL, Q4_D_FF_SHEXP, 1, st);

    cudaEventSynchronize(m->ev_router);
    int32_t top_ids[Q4_N_EXPERTS_USED];
    float   top_w[Q4_N_EXPERTS_USED];
    int n_act = prune_top8_weights(m->h_top8_ids, m->h_top8_w, m->active_experts, m->exp_min_ratio, top_ids, top_w);
    m->stat_exp_kept  += (uint64_t)n_act;
    m->stat_exp_calls += 1;

    Q4LayerFetchPlan plan;
    q4_nvme_begin_layer_experts_n(&m->nvme, l, top_ids, n_act, &plan);

    for (int k = 0; k < n_act; k++) {
        if (!plan.is_hit[k]) continue;
        int sidx = plan.slot_idx[k];
        int ekey = l * Q4_N_EXPERTS + plan.expert_id[k];
        const Q4ExpertRec *er = &m->weights.exp_recs[ekey];
        uint16_t d_type = m->nvme.exp_cache_down_type[ekey];
        const uint8_t *dp = (const uint8_t *)m->nvme.slots[sidx].d_ptr;
        q4_cuda_expert_gate_up_swiglu(dp + er->gate_off, dp + er->up_off, er->gate_type,
                                      m->d_cur, m->d_ffn_mid, Q4_D_FF_EXP, Q4_D_MODEL, st);
        if (hd) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, m->weights.d_hdmd_512, Q4_D_FF_EXP, Q4_D_FF_EXP, 512, 1, st);
        q4_cuda_expert_down_accum(dp + er->down_off, d_type,
                                  m->d_ffn_mid, m->d_ffn_out, top_w[k], NULL, Q4_D_MODEL, Q4_D_FF_EXP, 0, st);
        q4_nvme_release_slot(&m->nvme, sidx, st);
    }

    /* If Layer L had 0 misses, launch L+1 prefetch right after GPU hits are queued! */
    if (do_la && plan.n_misses == 0) {
        cudaEventSynchronize(m->ev_pf_router);
        q4_nvme_prefetch_layer_n(&m->nvme, l + 1, m->h_pf_top8_ids, m->active_experts, m->lookahead_max);
    }

    for (int m_i = 0; m_i < plan.n_misses; m_i++) {
        int k = q4_nvme_wait_next_miss(&m->nvme);
        if (k < 0) break;
        /* The microsecond L's last miss arrives, ev_pf_router is ALREADY done -> 0ms launch of L+1 prefetch! */
        if (do_la && m_i + 1 == plan.n_misses) {
            cudaEventSynchronize(m->ev_pf_router);
            q4_nvme_prefetch_layer_n(&m->nvme, l + 1, m->h_pf_top8_ids, m->active_experts, m->lookahead_max);
        }
        int sidx = plan.slot_idx[k];
        int ekey = l * Q4_N_EXPERTS + plan.expert_id[k];
        const Q4ExpertRec *er = &m->weights.exp_recs[ekey];
        uint16_t d_type = m->nvme.exp_cache_down_type[ekey];
        const uint8_t *dp = (const uint8_t *)m->nvme.slots[sidx].d_ptr;
        q4_cuda_expert_gate_up_swiglu(dp + er->gate_off, dp + er->up_off, er->gate_type,
                                      m->d_cur, m->d_ffn_mid, Q4_D_FF_EXP, Q4_D_MODEL, st);
        if (hd) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, m->weights.d_hdmd_512, Q4_D_FF_EXP, Q4_D_FF_EXP, 512, 1, st);
        q4_cuda_expert_down_accum(dp + er->down_off, d_type,
                                  m->d_ffn_mid, m->d_ffn_out, top_w[k], NULL, Q4_D_MODEL, Q4_D_FF_EXP, 0, st);
        q4_nvme_release_slot(&m->nvme, sidx, st);
    }

    q4_cuda_hc_combine(d_res, m->d_ffn_out, m->d_lo_inj + Q4_HC_LOW_RANK, st);
}

static void dispatch_batch_expert(Q4Model *m, int l, int e, int sidx,
                                  const int *exp_off, const int *exp_cnt,
                                  const float *hd_512, cudaStream_t st, bool release_pin) {
    int ekey = l * Q4_N_EXPERTS + e;
    const Q4ExpertRec *er = &m->weights.exp_recs[ekey];
    uint16_t d_type = m->nvme.exp_cache_down_type[ekey];
    const uint8_t *dp = (const uint8_t *)m->nvme.slots[sidx].d_ptr;
    const int cnt = exp_cnt[e];
    const int off = exp_off[e];

    /* Fast direct register-resident B=1/B=2/B=3 path for low-fanout routed experts;
     * Tensor Core WMMA (16x16 / 32x32 / 32x64 2D-tiled) for cnt >= 4! */
    if (cnt == 1) {
        int t0 = m->h_exp_tok_idx[off];
        float w0 = m->h_exp_tok_w[off];
        q4_cuda_expert_gate_up_swiglu(dp + er->gate_off, dp + er->up_off, er->gate_type,
                                      m->d_cur + (size_t)t0 * Q4_D_MODEL, m->d_ffn_mid,
                                      Q4_D_FF_EXP, Q4_D_MODEL, st);
        if (hd_512) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, hd_512, Q4_D_FF_EXP, Q4_D_FF_EXP, 512, 1, st);
        q4_cuda_expert_down_accum(dp + er->down_off, d_type,
                                  m->d_ffn_mid, m->d_ffn_out + (size_t)t0 * Q4_D_MODEL,
                                  w0, NULL, Q4_D_MODEL, Q4_D_FF_EXP, 0, st);
    } else if (cnt == 2) {
        int t0 = m->h_exp_tok_idx[off], t1 = m->h_exp_tok_idx[off + 1];
        float w0 = m->h_exp_tok_w[off], w1 = m->h_exp_tok_w[off + 1];
        q4_cuda_expert_gate_up_swiglu_b2(dp + er->gate_off, dp + er->up_off, er->gate_type,
                                         m->d_cur + (size_t)t0 * Q4_D_MODEL, m->d_cur + (size_t)t1 * Q4_D_MODEL,
                                         m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_EXP,
                                         Q4_D_FF_EXP, Q4_D_MODEL, st);
        if (hd_512) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, hd_512, Q4_D_FF_EXP, Q4_D_FF_EXP, 512, 2, st);
        q4_cuda_expert_down_accum_b2(dp + er->down_off, d_type,
                                     m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_EXP,
                                     m->d_ffn_out + (size_t)t0 * Q4_D_MODEL, m->d_ffn_out + (size_t)t1 * Q4_D_MODEL,
                                     w0, w1, NULL, NULL, Q4_D_MODEL, Q4_D_FF_EXP, 0, st);
    } else if (cnt == 3) {
        int t0 = m->h_exp_tok_idx[off], t1 = m->h_exp_tok_idx[off + 1], t2 = m->h_exp_tok_idx[off + 2];
        float w0 = m->h_exp_tok_w[off], w1 = m->h_exp_tok_w[off + 1], w2 = m->h_exp_tok_w[off + 2];
        q4_cuda_expert_gate_up_swiglu_b3(dp + er->gate_off, dp + er->up_off, er->gate_type,
                                         m->d_cur + (size_t)t0 * Q4_D_MODEL, m->d_cur + (size_t)t1 * Q4_D_MODEL, m->d_cur + (size_t)t2 * Q4_D_MODEL,
                                         m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_EXP, m->d_ffn_mid + 2 * Q4_D_FF_EXP,
                                         Q4_D_FF_EXP, Q4_D_MODEL, st);
        if (hd_512) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, hd_512, Q4_D_FF_EXP, Q4_D_FF_EXP, 512, 3, st);
        q4_cuda_expert_down_accum_b3(dp + er->down_off, d_type,
                                     m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_EXP, m->d_ffn_mid + 2 * Q4_D_FF_EXP,
                                     m->d_ffn_out + (size_t)t0 * Q4_D_MODEL, m->d_ffn_out + (size_t)t1 * Q4_D_MODEL, m->d_ffn_out + (size_t)t2 * Q4_D_MODEL,
                                     w0, w1, w2, NULL, NULL, NULL, Q4_D_MODEL, Q4_D_FF_EXP, 0, st);
    } else {
        q4_cuda_expert_indexed_accum(dp + er->gate_off, dp + er->up_off, dp + er->down_off,
                                     er->gate_type, d_type,
                                     m->d_cur, m->d_ffn_mid, m->d_ffn_out,
                                     m->d_exp_tok_idx + off, m->d_exp_tok_w + off,
                                     hd_512, cnt, Q4_D_MODEL, Q4_D_FF_EXP, Q4_D_MODEL, st);
    }
    if (release_pin) {
        q4_nvme_release_slot(&m->nvme, sidx, st);
    } else {
        Q4CacheSlot *s = &m->nvme.slots[sidx];
        cudaEventRecord(s->gpu_done_evt, st);
        s->evt_pending = true;
    }
}

static void drain_miss_wave(Q4Model *m, int l, const Q4LayerFetchPlan *plan,
                            const int *exp_off, const int *exp_cnt,
                            const float *hd_512, cudaStream_t st) {
    for (int k = 0; k < plan->n_total; k++) {
        if (!plan->is_hit[k]) continue;
        dispatch_batch_expert(m, l, plan->expert_id[k], plan->slot_idx[k],
                              exp_off, exp_cnt, hd_512, st, true);
    }
    for (int i = 0; i < plan->n_misses; i++) {
        int k = q4_nvme_wait_next_miss(&m->nvme);
        if (k < 0) break;
        dispatch_batch_expert(m, l, plan->expert_id[k], plan->slot_idx[k],
                              exp_off, exp_cnt, hd_512, st, true);
    }
}

/* ============================================================================
 * Helper: Batched Sub-Block B (MoE FFN with CSR Grouping & Zero-Bubble NVMe Ring)
 *         Works for L0..L39 AND L40 MTP during Batched Prefill (B = 2..1024)!
 * ============================================================================ */

static void run_subblock_b_batch(Q4Model *m, int l, const Q4LayerWeights *L, float *d_res_batch, int B) {
    cudaStream_t st = m->stream;
    const bool hd = (m->weights.has_hadamard && l < Q4_N_LAYERS);
    const float *hd_512 = hd ? m->weights.d_hdmd_512 : NULL;
    const int Mb = m->micro_batch;

    /* Micro-batched HC_ffn prep (keeps d_xn/d_hc_gate at Mb<=128 while writing full d_cur[B] & d_lo_inj[B]!) */
    for (int t0 = 0; t0 < B; t0 += Mb) {
        int cb = (B - t0 > Mb) ? Mb : (B - t0);
        float *res_p = d_res_batch + (size_t)t0 * Q4_HC_DIM;
        float *lo_p  = m->d_lo_inj + (size_t)t0 * 260;
        float *cur_p = m->d_cur    + (size_t)t0 * Q4_D_MODEL;
        q4_cuda_hc_grouped_rmsnorm_batch(res_p, (const float *)L->hc_ffn_norm.ptr, m->d_xn, cb, Q4_RMS_EPS, st);
        q4_cuda_gemm_batch(L->hc_ffn_down_inject.ptr, L->hc_ffn_down_inject.type, m->d_xn, lo_p, 260, Q4_HC_DIM, cb, 0.25f, st);
        q4_cuda_silu_inplace_strided(lo_p, Q4_HC_LOW_RANK, 260, cb, st);
        if (hd) q4_cuda_hadamard_strided(lo_p, lo_p, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, cb, st);
        q4_cuda_gemm_batch_xstride(L->hc_ffn_up.ptr, L->hc_ffn_up.type, lo_p, 260, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, cb, 1.0f, st);
        q4_cuda_hc_pre_gated_mean_batch(m->d_xn, m->d_hc_gate, cur_p, cb, st);
    }

    /* Full-Batch Router & Shared Expert Gate read UNROTATED d_cur[0..B-1] */
    q4_cuda_gemm_batch(L->ffn_gate_inp.ptr, L->ffn_gate_inp.type, m->d_cur, m->d_router_logits, Q4_N_EXPERTS, Q4_D_MODEL, B, 1.0f, st);
    q4_cuda_router_top8_batch(m->d_router_logits, m->d_top8_ids, m->d_top8_w, B, st);
    cudaEventRecord(m->ev_router, st);

    /* Queue Full-Batch Shared Expert immediately (Tensor Core WMMA across all B tokens!) */
    q4_cuda_shexp_gate_batch((const float *)L->ffn_gate_inp_shexp.ptr, m->d_cur, m->d_shexp_gate, B, st);
    if (hd) q4_cuda_hadamard_strided(m->d_cur, m->d_cur, m->weights.d_hdmd_2048, Q4_D_MODEL, Q4_D_MODEL, 512, B, st);

    q4_cuda_shexp_batch(L->ffn_gate_shexp.ptr, L->ffn_up_shexp.ptr, L->ffn_down_shexp.ptr,
                        L->ffn_gate_shexp.type, L->ffn_down_shexp.type,
                        m->d_cur, m->d_ffn_mid, m->d_ffn_out, m->d_shexp_gate, hd_512,
                        Q4_D_MODEL, Q4_D_FF_SHEXP, Q4_D_MODEL, B, st);

    cudaEventSynchronize(m->ev_router);
    /* Reap any cross-layer pre-streamed experts for layer l as instant 0ms hits (or cancel if mismatch) */
    q4_nvme_finish_prefetch_for_layer(&m->nvme, l);

    /* Prune & group active router selections into a flat CSR table in zero-copy h_exp_tok_idx/w */
    int32_t *pruned_ids = m->h_pruned_ids;
    float   *pruned_w   = m->h_pruned_w;
    int     *pruned_n   = m->h_pruned_n;

    int exp_cnt[Q4_N_EXPERTS];
    int exp_off[Q4_N_EXPERTS];
    int exp_cur[Q4_N_EXPERTS];
    memset(exp_cnt, 0, sizeof(exp_cnt));

    for (int t = 0; t < B; t++) {
        int32_t *pids = pruned_ids + (size_t)t * Q4_N_EXPERTS_USED;
        float   *pw   = pruned_w   + (size_t)t * Q4_N_EXPERTS_USED;
        int na = prune_top8_weights(m->h_top8_ids + t * 8, m->h_top8_w + t * 8,
                                    m->active_experts, m->exp_min_ratio, pids, pw);
        pruned_n[t] = na;
        m->stat_exp_kept  += (uint64_t)na;
        m->stat_exp_calls += 1;
        for (int k = 0; k < na; k++) exp_cnt[pids[k]]++;
    }

    int running = 0;
    int hit_exps[Q4_N_EXPERTS], hit_slots[Q4_N_EXPERTS], n_hits = 0;
    int32_t miss_exps[Q4_N_EXPERTS];
    int n_misses = 0;

    for (int e = 0; e < Q4_N_EXPERTS; e++) {
        exp_off[e] = running;
        exp_cur[e] = running;
        running += exp_cnt[e];
        if (exp_cnt[e] > 0) {
            int slot = q4_nvme_try_pin_hit(&m->nvme, l, e);
            if (slot >= 0) {
                hit_exps[n_hits]  = e;
                hit_slots[n_hits] = slot;
                n_hits++;
            } else {
                miss_exps[n_misses++] = e;
            }
        }
    }

    for (int t = 0; t < B; t++) {
        const int32_t *pids = pruned_ids + (size_t)t * Q4_N_EXPERTS_USED;
        const float   *pw   = pruned_w   + (size_t)t * Q4_N_EXPERTS_USED;
        int na = pruned_n[t];
        for (int k = 0; k < na; k++) {
            int e = pids[k];
            int p = exp_cur[e]++;
            m->h_exp_tok_idx[p] = t;
            m->h_exp_tok_w[p]   = pw[k];
        }
    }

    bool hits_done = false;
    /* For MTP (32 dedicated slots), if many slots are pinned by hits, release hits first so ring gets full 24 slots */
    if (l == Q4_N_LAYERS && m->nvme.n_mtp_slots > 0 && n_misses > Q4_MAX_BATCH_EXPERTS &&
        (m->nvme.n_mtp_slots - n_hits) < 12) {
        for (int i = 0; i < n_hits; i++) {
            dispatch_batch_expert(m, l, hit_exps[i], hit_slots[i], exp_off, exp_cnt, hd_512, st, true);
        }
        hits_done = true;
    }

    /* Fast path: Continuous Zero-Bubble NVMe Prefill Ring (0 wave stalls, 0 Protected-cache pollution!) */
    int ring_cap = (n_misses > Q4_MAX_BATCH_EXPERTS)
                 ? q4_nvme_prefill_ring_begin(&m->nvme, l, (l == Q4_N_LAYERS) ? 24 : Q4_STREAM_RING_MAX)
                 : 0;

    if (ring_cap > 0) {
        int next_sub = 0;
        int init_n = (n_misses < ring_cap) ? n_misses : ring_cap;
        for (int r = 0; r < init_n; r++) {
            q4_nvme_prefill_ring_push(&m->nvme, r, miss_exps[next_sub++]);
        }

        if (!hits_done) {
            for (int i = 0; i < n_hits; i++) {
                dispatch_batch_expert(m, l, hit_exps[i], hit_slots[i], exp_off, exp_cnt, hd_512, st, true);
            }
            hits_done = true;
        }

        int gpu_fifo[Q4_STREAM_RING_MAX];
        int fifo_head = 0, fifo_tail = 0, fifo_cnt = 0;
        int inflight_nvme = init_n;

        for (int done = 0; done < n_misses; done++) {
            int sidx = -1, eid = -1;
            int r = q4_nvme_prefill_ring_wait(&m->nvme, &sidx, &eid);
            if (r < 0) break;
            inflight_nvme--;

            dispatch_batch_expert(m, l, eid, sidx, exp_off, exp_cnt, hd_512, st, false);
            gpu_fifo[fifo_tail] = r;
            fifo_tail = (fifo_tail + 1) % Q4_STREAM_RING_MAX;
            fifo_cnt++;

            while (next_sub < n_misses && fifo_cnt > 0) {
                int old_r = gpu_fifo[fifo_head];
                Q4CacheSlot *os = &m->nvme.slots[m->nvme.stream_slots[old_r]];
                if (os->evt_pending && cudaEventQuery(os->gpu_done_evt) != cudaSuccess) {
                    if (inflight_nvme >= 8) break;
                    cudaEventSynchronize(os->gpu_done_evt);
                }
                os->evt_pending = false;
                fifo_head = (fifo_head + 1) % Q4_STREAM_RING_MAX;
                fifo_cnt--;
                q4_nvme_prefill_ring_push(&m->nvme, old_r, miss_exps[next_sub++]);
                inflight_nvme++;
            }
        }

        q4_nvme_prefill_ring_end(&m->nvme, st);
    } else {
        /* Small-miss or io_uring wave fallback */
        int min_main_cls = (m->nvme.n_cls_main == 2 && m->nvme.cls_n_slots[1] < m->nvme.cls_n_slots[0])
                           ? m->nvme.cls_n_slots[1] : m->nvme.cls_n_slots[0];
        const int pool_cap = (l == Q4_N_LAYERS && m->nvme.n_mtp_slots > 0)
                             ? m->nvme.n_mtp_slots : min_main_cls;
        const int max_wave = (pool_cap < Q4_MAX_BATCH_EXPERTS) ? pool_cap : Q4_MAX_BATCH_EXPERTS;
        int avail_for_wave0 = (!hits_done && pool_cap > n_hits) ? (pool_cap - n_hits) : (hits_done ? pool_cap : 0);

        Q4LayerFetchPlan plan0;
        int wave0 = n_misses;
        if (wave0 > max_wave)        wave0 = max_wave;
        if (wave0 > avail_for_wave0) wave0 = avail_for_wave0;
        if (wave0 > 0) {
            q4_nvme_begin_layer_experts_n(&m->nvme, l, miss_exps, wave0, &plan0);
        }

        if (!hits_done) {
            for (int i = 0; i < n_hits; i++) {
                dispatch_batch_expert(m, l, hit_exps[i], hit_slots[i], exp_off, exp_cnt, hd_512, st, true);
            }
        }

        if (wave0 > 0) {
            drain_miss_wave(m, l, &plan0, exp_off, exp_cnt, hd_512, st);
        }

        for (int wbase = wave0; wbase < n_misses; wbase += max_wave) {
            int wn = (n_misses - wbase > max_wave) ? max_wave : (n_misses - wbase);
            Q4LayerFetchPlan plan;
            q4_nvme_begin_layer_experts_n(&m->nvme, l, miss_exps + wbase, wn, &plan);
            drain_miss_wave(m, l, &plan, exp_off, exp_cnt, hd_512, st);
        }
    }

    /* Cross-Layer Pre-Streaming during large prefill (B >= 128 -> >98% of all 256 experts fire!):
     * Keep NVMe 100% busy loading Layer L+1's first 24 cold experts during Layer L GPU tail + L+1 Sub-block A! */
    if (B >= 128 && l + 1 < Q4_N_LAYERS) {
        int32_t cand[Q4_MAX_BATCH_EXPERTS];
        int nc = 0;
        int nl = l + 1;
        for (int e = 0; e < Q4_N_EXPERTS && nc < Q4_MAX_BATCH_EXPERTS; e++) {
            if (m->nvme.key_to_slot[nl * Q4_N_EXPERTS + e] < 0) cand[nc++] = e;
        }
        if (nc > 0) q4_nvme_prefetch_layer_n(&m->nvme, nl, cand, nc, nc);
    }

    q4_cuda_hc_combine_batch(d_res_batch, m->d_ffn_out, m->d_lo_inj, 260, B, st);
}

/* ============================================================================
 * MTP blk.40: Single Step (Draft & Chaining) + Batched Prefill / Catch-Up
 * ============================================================================ */

#define Q4_EXEC_GRAPH_BLOCK(exec_slot, st, BLOCK) do { \
    if (m->use_cuda_graphs && (exec_slot) == NULL && !m->graph_capture_failed) { \
        cudaGraph_t _g = NULL; \
        if (cudaStreamBeginCapture((st), cudaStreamCaptureModeThreadLocal) == cudaSuccess) { \
            BLOCK; \
            if (cudaStreamEndCapture((st), &_g) == cudaSuccess && _g != NULL) { \
                cudaGraphExec_t _ge = NULL; \
                if (cudaGraphInstantiate(&_ge, _g, 0) == cudaSuccess) { \
                    (exec_slot) = _ge; \
                } else { \
                    m->graph_capture_failed = true; \
                } \
                cudaGraphDestroy(_g); \
            } else { \
                m->graph_capture_failed = true; \
            } \
        } else { \
            m->graph_capture_failed = true; \
        } \
        if ((exec_slot) != NULL) { \
            cudaGraphLaunch((exec_slot), (st)); \
        } else { \
            BLOCK; \
        } \
    } else if ((exec_slot) != NULL) { \
        cudaGraphLaunch((exec_slot), (st)); \
    } else { \
        BLOCK; \
    } \
} while (0)

const float *q4_model_mtp_step(Q4Model *m, int32_t token_id, const float *d_h_prev,
                               int mtp_pos, bool compute_logits, bool save_chain) {
    if (m->mtp_draft_k == 0 || mtp_pos >= m->max_ctx) return NULL;
    cudaStream_t st = m->stream;
    const Q4LayerWeights *L40 = &m->weights.layers[Q4_N_LAYERS];

    fetch_dequant_embd(m, &token_id, 1, m->d_embd, st);
    q4_cuda_mtp_eh_prep(m->d_embd, d_h_prev,
                        (const float *)L40->nextn_enorm.ptr, (const float *)L40->nextn_hnorm.ptr,
                        m->d_eh_in, Q4_RMS_EPS, st);
    for (int c = 0; c < Q4_HC_COUNT; c++) {
        q4_cuda_gemv(L40->nextn_eh_proj.ptr, L40->nextn_eh_proj.type,
                     m->d_eh_in + c * (2 * Q4_D_MODEL),
                     m->d_res_hc_mtp + c * Q4_D_MODEL,
                     Q4_D_MODEL, 2 * Q4_D_MODEL, 1.0f, st);
    }

    run_subblock_a_b1(m, Q4_N_LAYERS, L40, m->d_res_hc_mtp, mtp_pos, 0, 0, m->d_k_cache_mtp, m->d_v_cache_mtp);
    run_subblock_b_b1(m, Q4_N_LAYERS, L40, m->d_res_hc_mtp);

    if (save_chain) {
        cudaMemcpyAsync(m->d_h_mtp_chain, m->d_res_hc_mtp, Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    if (!compute_logits) {
        return NULL;
    }

    Q4_EXEC_GRAPH_BLOCK(m->g_mtp_head, st, {
        q4_cuda_hc_grouped_rmsnorm(m->d_res_hc_mtp, (const float *)L40->nextn_hc_head_norm.ptr, m->d_xn, Q4_RMS_EPS, st);
        q4_cuda_gemv(L40->nextn_hc_head_down.ptr, L40->nextn_hc_head_down.type, m->d_xn, m->d_lo_inj, Q4_HC_LOW_RANK, Q4_HC_DIM, 0.25f, st);
        q4_cuda_silu_inplace(m->d_lo_inj, Q4_HC_LOW_RANK, st);
        q4_cuda_gemv(L40->nextn_hc_head_up.ptr, L40->nextn_hc_head_up.type, m->d_lo_inj, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, st);
        q4_cuda_hc_pre_gated_mean(m->d_xn, m->d_hc_gate, m->d_cur, st);
        run_lm_head_b1(m, m->d_cur, m->d_logits[1], st);
    });

    cudaStreamSynchronize(st);
    return m->h_logits[1];
}

static void run_mtp_subblock_a_batch(Q4Model *m, const Q4LayerWeights *L40,
                                     float *d_res_batch, int pos0, int B) {
    cudaStream_t st = m->stream;
    const int Mb = m->micro_batch;
    for (int t0 = 0; t0 < B; t0 += Mb) {
        int cb = (B - t0 > Mb) ? Mb : (B - t0);
        float *res_p = d_res_batch + (size_t)t0 * Q4_HC_DIM;
        q4_cuda_hc_grouped_rmsnorm_batch(res_p, (const float *)L40->hc_attn_norm.ptr, m->d_xn, cb, Q4_RMS_EPS, st);
        q4_cuda_gemm_batch(L40->hc_attn_down_inject.ptr, L40->hc_attn_down_inject.type, m->d_xn, m->d_lo_inj, 260, Q4_HC_DIM, cb, 0.25f, st);
        q4_cuda_silu_inplace_strided(m->d_lo_inj, Q4_HC_LOW_RANK, 260, cb, st);
        q4_cuda_gemm_batch_xstride(L40->hc_attn_up.ptr, L40->hc_attn_up.type, m->d_lo_inj, 260, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, cb, 1.0f, st);
        q4_cuda_hc_pre_gated_mean_batch(m->d_xn, m->d_hc_gate, m->d_cur, cb, st);

        q4_cuda_gemm_batch(L40->attn_q.ptr, L40->attn_q.type, m->d_cur, m->d_qfull, 8192, Q4_D_MODEL, cb, 1.0f, st);
        q4_cuda_gemm_batch(L40->attn_k.ptr, L40->attn_k.type, m->d_cur, m->d_k,     512,  Q4_D_MODEL, cb, 1.0f, st);
        q4_cuda_gemm_batch(L40->attn_v.ptr, L40->attn_v.type, m->d_cur, m->d_v,     512,  Q4_D_MODEL, cb, 1.0f, st);
        q4_cuda_attn_prep_rope_kv_batch(m->d_qfull, m->d_k, m->d_v,
                                        (const float *)L40->attn_q_norm.ptr, (const float *)L40->attn_k_norm.ptr,
                                        m->d_q_rot, m->d_attn_gate, m->d_k_cache_mtp, m->d_v_cache_mtp,
                                        m->kv_type, pos0 + t0, cb, Q4_RMS_EPS, st);
        q4_cuda_gqa_decode_gated_batch(m->d_q_rot, m->d_k_cache_mtp, m->d_v_cache_mtp, m->kv_type,
                                       m->d_attn_gate, m->d_attn_cat, m->d_attn_split, pos0 + t0, cb, st);
        q4_cuda_gemm_batch(L40->attn_output.ptr, L40->attn_output.type, m->d_attn_cat, m->d_block_out, Q4_D_MODEL, 4096, cb, 1.0f, st);
        q4_cuda_hc_combine_batch(res_p, m->d_block_out, m->d_lo_inj, 260, cb, st);
    }
}

void q4_model_mtp_prefill_chunk(Q4Model *m, const int32_t *tokens, const float *d_h_in_batch,
                                int pos0, int B) {
    if (m->mtp_draft_k == 0 || B <= 0 || pos0 + B > m->max_ctx) return;
    if (B == 1) {
        q4_model_mtp_step(m, tokens[0], d_h_in_batch, pos0, false, false);
        return;
    }
    cudaStream_t st = m->stream;
    const Q4LayerWeights *L40 = &m->weights.layers[Q4_N_LAYERS];

    fetch_dequant_embd(m, tokens, B, m->d_embd, st);
    q4_cuda_mtp_eh_prep_batch(m->d_embd, d_h_in_batch,
                              (const float *)L40->nextn_enorm.ptr, (const float *)L40->nextn_hnorm.ptr,
                              m->d_eh_in, B, Q4_RMS_EPS, st);
    q4_cuda_gemm_batch(L40->nextn_eh_proj.ptr, L40->nextn_eh_proj.type,
                       m->d_eh_in, m->d_res_hc_mtp,
                       Q4_D_MODEL, 2 * Q4_D_MODEL, B * Q4_HC_COUNT, 1.0f, st);

    run_mtp_subblock_a_batch(m, L40, m->d_res_hc_mtp, pos0, B);
    run_subblock_b_batch(m, Q4_N_LAYERS, L40, m->d_res_hc_mtp, B);
}

/* Zero-Extra-RAM In-Place MTP Prefill for B = 2..1024:
 * Transforms d_res_hc[0..B-1] into blk.40 hidden states in reverse Mb<=128 slices! */
static void run_mtp_prefill_inplace(Q4Model *m, const int32_t *tokens, int pos0, int B) {
    if (m->mtp_draft_k == 0 || B <= 0 || pos0 + B > m->max_ctx) return;
    cudaStream_t st = m->stream;
    const Q4LayerWeights *L40 = &m->weights.layers[Q4_N_LAYERS];
    const int Mb = m->micro_batch;

    /* Save L39 output of last token before overwriting d_res_hc in-place */
    cudaMemcpyAsync(m->d_h_nextn[0], m->d_res_hc + (size_t)(B - 1) * Q4_HC_DIM,
                    Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);

    fetch_dequant_embd(m, tokens, B, m->d_embd, st);

    /* Reverse slice order guarantees d_res_hc[t-1] is unread until slice containing t executes! */
    for (int end = B; end > 0; ) {
        int cb = (end > Mb) ? Mb : end;
        int t0 = end - cb;
        end = t0;
        if (t0 > 0) {
            q4_cuda_mtp_eh_prep_batch(m->d_embd + (size_t)t0 * Q4_D_MODEL,
                                      m->d_res_hc + (size_t)(t0 - 1) * Q4_HC_DIM,
                                      (const float *)L40->nextn_enorm.ptr, (const float *)L40->nextn_hnorm.ptr,
                                      m->d_eh_in, cb, Q4_RMS_EPS, st);
        } else {
            q4_cuda_mtp_eh_prep_batch(m->d_embd, m->d_h_pending,
                                      (const float *)L40->nextn_enorm.ptr, (const float *)L40->nextn_hnorm.ptr,
                                      m->d_eh_in, 1, Q4_RMS_EPS, st);
            if (cb > 1) {
                q4_cuda_mtp_eh_prep_batch(m->d_embd + Q4_D_MODEL, m->d_res_hc,
                                          (const float *)L40->nextn_enorm.ptr, (const float *)L40->nextn_hnorm.ptr,
                                          m->d_eh_in + (size_t)Q4_HC_COUNT * (2 * Q4_D_MODEL), cb - 1, Q4_RMS_EPS, st);
            }
        }
        q4_cuda_gemm_batch(L40->nextn_eh_proj.ptr, L40->nextn_eh_proj.type,
                           m->d_eh_in, m->d_res_hc + (size_t)t0 * Q4_HC_DIM,
                           Q4_D_MODEL, 2 * Q4_D_MODEL, cb * Q4_HC_COUNT, 1.0f, st);
    }

    cudaMemcpyAsync(m->d_h_pending, m->d_h_nextn[0], Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);

    run_mtp_subblock_a_batch(m, L40, m->d_res_hc, pos0, B);
    run_subblock_b_batch(m, Q4_N_LAYERS, L40, m->d_res_hc, B);
}

void q4_model_mtp_set_pending(Q4Model *m, int which) {
    if (m->mtp_draft_k == 0 || which < 0 || which >= 3) return;
    cudaMemcpyAsync(m->d_h_pending, m->d_h_nextn[which], Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, m->stream);
}

/* ============================================================================
 * B=1 Single-Token Forward Pass
 * ============================================================================ */

const float *q4_model_forward_token(Q4Model *m, int32_t token_id, bool compute_logits) {
    if (m->cur_pos >= m->max_ctx) {
        fprintf(stderr, "Context limit reached (%d)\n", m->max_ctx);
        return NULL;
    }

    const int pos = m->cur_pos;
    const int sl  = m->active_slot;
    m->token_history[pos] = token_id;
    cudaStream_t st = m->stream;

    uint64_t ple_rows[16];
    compute_ple_rows(&m->weights.fhdr, m->token_history, pos, ple_rows);
    q4_nvme_prefetch_ple_async(&m->nvme, ple_rows, 1);

    fetch_dequant_embd(m, &token_id, 1, m->d_embd, st);
    q4_cuda_hc_init(m->d_embd, m->d_res_hc, st);

    for (int l = 0; l < Q4_N_LAYERS; l++) {
        const Q4LayerWeights *L = &m->weights.layers[l];

        if (L->has_ple) {
            q4_nvme_wait_ple(&m->nvme);
            q4_cuda_dequant_iq4_nl_buf(m->nvme.d_ple_raw, m->d_ple_emb, Q4_D_MODEL, st);
            q4_cuda_gemv(L->ple_key.ptr,   L->ple_key.type,   m->d_ple_emb, m->d_qfull,     Q4_HC_DIM,  Q4_D_MODEL, 1.0f, st);
            q4_cuda_gemv(L->ple_value.ptr, L->ple_value.type, m->d_ple_emb, m->d_block_out, Q4_D_MODEL, Q4_D_MODEL, 1.0f, st);
            q4_cuda_ple_gated_value(m->d_qfull, m->d_block_out, m->d_res_hc,
                                    (const float *)L->ple_norm_key.ptr, (const float *)L->ple_norm_query.ptr,
                                    m->d_xn, Q4_RMS_EPS, st);
            q4_cuda_ple_conv_add_io(m->d_res_hc, m->d_xn, (const float *)L->ple_norm_conv.ptr,
                                    L->ple_conv1d.ptr, m->d_ple_hist[sl], m->d_ple_hist[sl],
                                    m->d_hc_gate, Q4_RMS_EPS, st);
        }

        run_subblock_a_b1(m, l, L, m->d_res_hc, pos, sl, sl, NULL, NULL);
        run_subblock_b_b1(m, l, L, m->d_res_hc);
    }

    m->cur_pos++;

    if (m->mtp_draft_k > 0) {
        cudaMemcpyAsync(m->d_h_nextn[0], m->d_res_hc, Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    if (compute_logits) {
        q4_cuda_hc_grouped_rmsnorm(m->d_res_hc, (const float *)m->weights.output_hc_norm.ptr, m->d_xn, Q4_RMS_EPS, st);
        q4_cuda_gemv(m->weights.output_hc_down.ptr, m->weights.output_hc_down.type, m->d_xn, m->d_lo_inj, Q4_HC_LOW_RANK, Q4_HC_DIM, 0.25f, st);
        q4_cuda_silu_inplace(m->d_lo_inj, Q4_HC_LOW_RANK, st);
        if (m->weights.has_hadamard) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, Q4_HC_LOW_RANK, 256, 1, st);
        q4_cuda_gemv(m->weights.output_hc_up.ptr, m->weights.output_hc_up.type, m->d_lo_inj, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, st);
        q4_cuda_hc_pre_gated_mean(m->d_xn, m->d_hc_gate, m->d_cur, st);
        run_lm_head_b1(m, m->d_cur, m->d_logits[0], st);
    }

    if (m->mtp_draft_k > 0) {
        q4_model_mtp_step(m, token_id, m->d_h_pending, pos, false, false);
        cudaMemcpyAsync(m->d_h_pending, m->d_h_nextn[0], Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    if (!compute_logits) return NULL;
    cudaStreamSynchronize(st);
    return m->h_logits[0];
}

/* ============================================================================
 * Batched Prefill Chunk (B = 1..1024 tokens in ONE pass over all 256 experts!)
 * ============================================================================ */

const float *q4_model_prefill_chunk(Q4Model *m, const int32_t *tokens, int B, bool compute_last_logits) {
    if (B <= 0) return NULL;
    if (B == 1) return q4_model_forward_token(m, tokens[0], compute_last_logits);
    if (B > m->max_batch) {
        fprintf(stderr, "Prefill chunk %d exceeds max_batch %d\n", B, m->max_batch);
        return NULL;
    }
    if (m->cur_pos + B > m->max_ctx) {
        fprintf(stderr, "Context limit reached (%d)\n", m->max_ctx);
        return NULL;
    }

    const int pos0 = m->cur_pos;
    const int sl   = m->active_slot;
    const int Mb   = m->micro_batch;
    cudaStream_t st = m->stream;

    uint64_t *ple_rows = m->h_ple_rows_tmp;
    for (int t = 0; t < B; t++) {
        m->token_history[pos0 + t] = tokens[t];
        compute_ple_rows(&m->weights.fhdr, m->token_history, pos0 + t, ple_rows + (size_t)t * Q4_PLE_N_HEADS);
    }
    q4_nvme_prefetch_ple_async(&m->nvme, ple_rows, B);

    fetch_dequant_embd(m, tokens, B, m->d_embd, st);
    q4_cuda_hc_init_batch(m->d_embd, m->d_res_hc, B, st);

    const bool hd = m->weights.has_hadamard;
    for (int l = 0; l < Q4_N_LAYERS; l++) {
        const Q4LayerWeights *L = &m->weights.layers[l];

        if (L->has_ple) {
            q4_nvme_wait_ple(&m->nvme);
            for (int t0 = 0; t0 < B; t0 += Mb) {
                int cb = (B - t0 > Mb) ? Mb : (B - t0);
                float *res_p = m->d_res_hc + (size_t)t0 * Q4_HC_DIM;
                q4_cuda_dequant_iq4_nl_ple_batch((const uint8_t *)m->nvme.d_ple_raw + (size_t)t0 * 2048ULL, m->d_ple_emb, cb, st);
                q4_cuda_gemm_batch(L->ple_key.ptr,   L->ple_key.type,   m->d_ple_emb, m->d_qfull,     Q4_HC_DIM,  Q4_D_MODEL, cb, 1.0f, st);
                q4_cuda_gemm_batch(L->ple_value.ptr, L->ple_value.type, m->d_ple_emb, m->d_block_out, Q4_D_MODEL, Q4_D_MODEL, cb, 1.0f, st);
                q4_cuda_ple_gated_value_batch(m->d_qfull, m->d_block_out, res_p,
                                              (const float *)L->ple_norm_key.ptr, (const float *)L->ple_norm_query.ptr,
                                              m->d_xn, cb, Q4_RMS_EPS, st);
                q4_cuda_ple_conv_add_batch(res_p, m->d_xn, (const float *)L->ple_norm_conv.ptr,
                                           L->ple_conv1d.ptr, m->d_ple_hist[sl], m->d_hc_gate, cb, Q4_RMS_EPS, st);
            }
        }

        /* Sub-block A in Mb<=128 micro-batches (WMMA 32x128 + Flash-GQA + 4x DeltaNet, only 24 MiB RAM!) */
        for (int t0 = 0; t0 < B; t0 += Mb) {
            int cb = (B - t0 > Mb) ? Mb : (B - t0);
            float *res_p = m->d_res_hc + (size_t)t0 * Q4_HC_DIM;
            q4_cuda_hc_grouped_rmsnorm_batch(res_p, (const float *)L->hc_attn_norm.ptr, m->d_xn, cb, Q4_RMS_EPS, st);
            q4_cuda_gemm_batch(L->hc_attn_down_inject.ptr, L->hc_attn_down_inject.type, m->d_xn, m->d_lo_inj, 260, Q4_HC_DIM, cb, 0.25f, st);
            q4_cuda_silu_inplace_strided(m->d_lo_inj, Q4_HC_LOW_RANK, 260, cb, st);
            if (hd) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, cb, st);
            q4_cuda_gemm_batch_xstride(L->hc_attn_up.ptr, L->hc_attn_up.type, m->d_lo_inj, 260, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, cb, 1.0f, st);
            q4_cuda_hc_pre_gated_mean_batch(m->d_xn, m->d_hc_gate, m->d_cur, cb, st);
            if (hd) q4_cuda_hadamard_strided(m->d_cur, m->d_cur, m->weights.d_hdmd_2048, Q4_D_MODEL, Q4_D_MODEL, 1024, cb, st);

            if (L->is_recurrent) {
                int sidx = q4_ssm_index(l);
                q4_cuda_gemm_batch(L->attn_qkv_gate.ptr,  L->attn_qkv_gate.type,  m->d_cur, m->d_qkvz, 12288, Q4_D_MODEL, cb, 1.0f, st);
                q4_cuda_gemm_batch(L->ssm_beta_alpha.ptr, L->ssm_beta_alpha.type, m->d_cur, m->d_ba,   64,    Q4_D_MODEL, cb, 1.0f, st);
                q4_cuda_ssm_conv_silu_batch(m->d_qkvz, m->d_ssm_conv[sl][sidx], (const float *)L->ssm_conv1d.ptr, m->d_qkv_out, cb, st);
                q4_cuda_ssm_l2_norm_qk_batch(m->d_qkv_out, cb, Q4_RMS_EPS, st);
                q4_cuda_ssm_deltanet_step_batch(m->d_qkv_out, m->d_ba, (const float *)L->ssm_dt_bias.ptr,
                                                (const float *)L->ssm_a.ptr, m->d_ssm_state[sl][sidx], m->d_ssm_out, cb, st);
                q4_cuda_ssm_gated_rmsnorm_batch(m->d_ssm_out, m->d_qkvz, (const float *)L->ssm_norm.ptr, m->d_ssm_norm, cb, Q4_RMS_EPS, st);
                if (hd) q4_cuda_hadamard_strided(m->d_ssm_norm, m->d_ssm_norm, m->weights.d_hdmd_4096, Q4_SSM_INNER_DIM, Q4_SSM_INNER_DIM, 1024, cb, st);
                q4_cuda_gemm_batch(L->ssm_out.ptr, L->ssm_out.type, m->d_ssm_norm, m->d_block_out, Q4_D_MODEL, Q4_SSM_INNER_DIM, cb, 1.0f, st);
            } else {
                int aidx = q4_full_attn_index(l);
                void *kc = m->d_k_cache[aidx], *vc = m->d_v_cache[aidx];
                q4_cuda_gemm_batch(L->attn_q.ptr, L->attn_q.type, m->d_cur, m->d_qfull, 8192, Q4_D_MODEL, cb, 1.0f, st);
                q4_cuda_gemm_batch(L->attn_k.ptr, L->attn_k.type, m->d_cur, m->d_k,     512,  Q4_D_MODEL, cb, 1.0f, st);
                q4_cuda_gemm_batch(L->attn_v.ptr, L->attn_v.type, m->d_cur, m->d_v,     512,  Q4_D_MODEL, cb, 1.0f, st);
                q4_cuda_attn_prep_rope_kv_batch(m->d_qfull, m->d_k, m->d_v,
                                                (const float *)L->attn_q_norm.ptr, (const float *)L->attn_k_norm.ptr,
                                                m->d_q_rot, m->d_attn_gate, kc, vc, m->kv_type, pos0 + t0, cb, Q4_RMS_EPS, st);
                q4_cuda_gqa_decode_gated_batch(m->d_q_rot, kc, vc, m->kv_type, m->d_attn_gate, m->d_attn_cat, m->d_attn_split, pos0 + t0, cb, st);
                if (hd) q4_cuda_hadamard_strided(m->d_attn_cat, m->d_attn_cat, m->weights.d_hdmd_4096, 4096, 4096, 1024, cb, st);
                q4_cuda_gemm_batch(L->attn_output.ptr, L->attn_output.type, m->d_attn_cat, m->d_block_out, Q4_D_MODEL, 4096, cb, 1.0f, st);
            }
            q4_cuda_hc_combine_batch(res_p, m->d_block_out, m->d_lo_inj, 260, cb, st);
        }

        /* Sub-block B across FULL B tokens (amortizes NVMe expert reads up to 16x!) */
        run_subblock_b_batch(m, l, L, m->d_res_hc, B);
    }

    m->cur_pos += B;

    /* Compute final logits BEFORE MTP overwrites d_res_hc in-place! */
    if (compute_last_logits) {
        const float *last_res = m->d_res_hc + (size_t)(B - 1) * Q4_HC_DIM;
        q4_cuda_hc_grouped_rmsnorm(last_res, (const float *)m->weights.output_hc_norm.ptr, m->d_xn, Q4_RMS_EPS, st);
        q4_cuda_gemv(m->weights.output_hc_down.ptr, m->weights.output_hc_down.type, m->d_xn, m->d_lo_inj, Q4_HC_LOW_RANK, Q4_HC_DIM, 0.25f, st);
        q4_cuda_silu_inplace(m->d_lo_inj, Q4_HC_LOW_RANK, st);
        if (hd) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, Q4_HC_LOW_RANK, 256, 1, st);
        q4_cuda_gemv(m->weights.output_hc_up.ptr, m->weights.output_hc_up.type, m->d_lo_inj, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, st);
        q4_cuda_hc_pre_gated_mean(m->d_xn, m->d_hc_gate, m->d_cur, st);
        run_lm_head_b1(m, m->d_cur, m->d_logits[0], st);
    }

    if (m->mtp_draft_k > 0) {
        run_mtp_prefill_inplace(m, tokens, pos0, B);
    }

    cudaStreamSynchronize(st);
    return compute_last_logits ? m->h_logits[0] : NULL;
}

/* ============================================================================
 * Speculative Verification: B=2 (--mtp 1) and B=3 (--mtp 2)
 * Unified Fused-Weight Path + Deduplicated Expert Union + 0.000 ms Rollback!
 * ============================================================================ */

static int run_verify_n(Q4Model *m, const int32_t *toks, int N) {
    if (m->mtp_draft_k < N - 1 || m->cur_pos + N > m->max_ctx) return -1;

    const int pos0 = m->cur_pos;
    const int s0   = m->active_slot;
    const int s1   = (s0 + 1) % m->n_state_slots;
    const int s2   = (s0 + 2) % m->n_state_slots;
    int s_in_arr[3]  = { s0, s0, s1 };
    int s_out_arr[3] = { s0, s1, s2 };
    cudaStream_t st  = m->stream;

    uint64_t ple_rows[3 * Q4_PLE_N_HEADS];
    for (int t = 0; t < N; t++) {
        m->token_history[pos0 + t] = toks[t];
        compute_ple_rows(&m->weights.fhdr, m->token_history, pos0 + t, ple_rows + t * Q4_PLE_N_HEADS);
    }
    q4_nvme_prefetch_ple_async(&m->nvme, ple_rows, N);

    fetch_dequant_embd(m, toks, N, m->d_embd, st);
    q4_cuda_hc_init_batch(m->d_embd, m->d_res_hc, N, st);

    const bool hd = m->weights.has_hadamard;
    const int ni = (N == 3) ? 1 : 0;
    for (int l = 0; l < Q4_N_LAYERS; l++) {
        const Q4LayerWeights *L = &m->weights.layers[l];

        if (L->has_ple) {
            q4_nvme_wait_ple(&m->nvme);
            q4_cuda_dequant_iq4_nl_ple_batch(m->nvme.d_ple_raw, m->d_ple_emb, N, st);
            q4_cuda_gemm_batch(L->ple_key.ptr,   L->ple_key.type,   m->d_ple_emb, m->d_qfull,     Q4_HC_DIM,  Q4_D_MODEL, N, 1.0f, st);
            q4_cuda_gemm_batch(L->ple_value.ptr, L->ple_value.type, m->d_ple_emb, m->d_block_out, Q4_D_MODEL, Q4_D_MODEL, N, 1.0f, st);
            q4_cuda_ple_gated_value_batch(m->d_qfull, m->d_block_out, m->d_res_hc,
                                          (const float *)L->ple_norm_key.ptr, (const float *)L->ple_norm_query.ptr,
                                          m->d_xn, N, Q4_RMS_EPS, st);
            for (int t = 0; t < N; t++) {
                q4_cuda_ple_conv_add_io(m->d_res_hc + t * Q4_HC_DIM, m->d_xn + t * Q4_HC_DIM,
                                        (const float *)L->ple_norm_conv.ptr, L->ple_conv1d.ptr,
                                        m->d_ple_hist[s_in_arr[t]], m->d_ple_hist[s_out_arr[t]],
                                        m->d_hc_gate, Q4_RMS_EPS, st);
            }
        }

        if (L->is_recurrent) {
            int sidx = q4_ssm_index(l);
            Q4_EXEC_GRAPH_BLOCK(m->g_v_ssm_pre[ni][l][s0], st, {
                q4_cuda_hc_grouped_rmsnorm_batch(m->d_res_hc, (const float *)L->hc_attn_norm.ptr, m->d_xn, N, Q4_RMS_EPS, st);
                q4_cuda_gemm_batch(L->hc_attn_down_inject.ptr, L->hc_attn_down_inject.type, m->d_xn, m->d_lo_inj, 260, Q4_HC_DIM, N, 0.25f, st);
                q4_cuda_silu_inplace_strided(m->d_lo_inj, Q4_HC_LOW_RANK, 260, N, st);
                if (hd) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, N, st);
                q4_cuda_gemm_batch_xstride(L->hc_attn_up.ptr, L->hc_attn_up.type, m->d_lo_inj, 260, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, N, 1.0f, st);
                q4_cuda_hc_pre_gated_mean_batch(m->d_xn, m->d_hc_gate, m->d_cur, N, st);
                if (hd) q4_cuda_hadamard_strided(m->d_cur, m->d_cur, m->weights.d_hdmd_2048, Q4_D_MODEL, Q4_D_MODEL, 1024, N, st);

                q4_cuda_gemm_batch(L->attn_qkv_gate.ptr,  L->attn_qkv_gate.type,  m->d_cur, m->d_qkvz, 12288, Q4_D_MODEL, N, 1.0f, st);
                q4_cuda_gemm_batch(L->ssm_beta_alpha.ptr, L->ssm_beta_alpha.type, m->d_cur, m->d_ba,   64,    Q4_D_MODEL, N, 1.0f, st);

                for (int t = 0; t < N; t++) {
                    q4_cuda_ssm_conv_silu_io(m->d_qkvz + t * 12288,
                                             m->d_ssm_conv[s_in_arr[t]][sidx], m->d_ssm_conv[s_out_arr[t]][sidx],
                                             (const float *)L->ssm_conv1d.ptr, m->d_qkv_out, st);
                    q4_cuda_ssm_l2_norm_qk(m->d_qkv_out, Q4_RMS_EPS, st);
                    q4_cuda_ssm_deltanet_step_io(m->d_qkv_out, m->d_ba + t * 64,
                                                 (const float *)L->ssm_dt_bias.ptr, (const float *)L->ssm_a.ptr,
                                                 m->d_ssm_state[s_in_arr[t]][sidx], m->d_ssm_state[s_out_arr[t]][sidx],
                                                 m->d_ssm_out + t * Q4_SSM_INNER_DIM, st);
                }
                q4_cuda_ssm_gated_rmsnorm_batch(m->d_ssm_out, m->d_qkvz, (const float *)L->ssm_norm.ptr, m->d_ssm_norm, N, Q4_RMS_EPS, st);
                if (hd) q4_cuda_hadamard_strided(m->d_ssm_norm, m->d_ssm_norm, m->weights.d_hdmd_4096, Q4_SSM_INNER_DIM, Q4_SSM_INNER_DIM, 1024, N, st);
                q4_cuda_gemm_batch(L->ssm_out.ptr, L->ssm_out.type, m->d_ssm_norm, m->d_block_out, Q4_D_MODEL, Q4_SSM_INNER_DIM, N, 1.0f, st);
                q4_cuda_hc_combine_batch(m->d_res_hc, m->d_block_out, m->d_lo_inj, 260, N, st);

                /* Sub-block B pre-NVMe: HC Mix + Router + Top8 */
                q4_cuda_hc_grouped_rmsnorm_batch(m->d_res_hc, (const float *)L->hc_ffn_norm.ptr, m->d_xn, N, Q4_RMS_EPS, st);
                q4_cuda_gemm_batch(L->hc_ffn_down_inject.ptr, L->hc_ffn_down_inject.type, m->d_xn, m->d_lo_inj, 260, Q4_HC_DIM, N, 0.25f, st);
                q4_cuda_silu_inplace_strided(m->d_lo_inj, Q4_HC_LOW_RANK, 260, N, st);
                if (hd) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, N, st);
                q4_cuda_gemm_batch_xstride(L->hc_ffn_up.ptr, L->hc_ffn_up.type, m->d_lo_inj, 260, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, N, 1.0f, st);
                q4_cuda_hc_pre_gated_mean_batch(m->d_xn, m->d_hc_gate, m->d_cur, N, st);
                q4_cuda_gemm_batch(L->ffn_gate_inp.ptr, L->ffn_gate_inp.type, m->d_cur, m->d_router_logits, Q4_N_EXPERTS, Q4_D_MODEL, N, 1.0f, st);
                q4_cuda_router_top8_batch(m->d_router_logits, m->d_top8_ids, m->d_top8_w, N, st);
            });
        } else {
            int aidx = q4_full_attn_index(l);
            void *kc = m->d_k_cache[aidx], *vc = m->d_v_cache[aidx];
            Q4_EXEC_GRAPH_BLOCK(m->g_v_attn_pre[ni][l], st, {
                q4_cuda_hc_grouped_rmsnorm_batch(m->d_res_hc, (const float *)L->hc_attn_norm.ptr, m->d_xn, N, Q4_RMS_EPS, st);
                q4_cuda_gemm_batch(L->hc_attn_down_inject.ptr, L->hc_attn_down_inject.type, m->d_xn, m->d_lo_inj, 260, Q4_HC_DIM, N, 0.25f, st);
                q4_cuda_silu_inplace_strided(m->d_lo_inj, Q4_HC_LOW_RANK, 260, N, st);
                if (hd) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, N, st);
                q4_cuda_gemm_batch_xstride(L->hc_attn_up.ptr, L->hc_attn_up.type, m->d_lo_inj, 260, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, N, 1.0f, st);
                q4_cuda_hc_pre_gated_mean_batch(m->d_xn, m->d_hc_gate, m->d_cur, N, st);
                if (hd) q4_cuda_hadamard_strided(m->d_cur, m->d_cur, m->weights.d_hdmd_2048, Q4_D_MODEL, Q4_D_MODEL, 1024, N, st);
                q4_cuda_gemm_batch(L->attn_q.ptr, L->attn_q.type, m->d_cur, m->d_qfull, 8192, Q4_D_MODEL, N, 1.0f, st);
                q4_cuda_gemm_batch(L->attn_k.ptr, L->attn_k.type, m->d_cur, m->d_k,     512,  Q4_D_MODEL, N, 1.0f, st);
                q4_cuda_gemm_batch(L->attn_v.ptr, L->attn_v.type, m->d_cur, m->d_v,     512,  Q4_D_MODEL, N, 1.0f, st);
            });
            q4_cuda_attn_prep_rope_kv_batch(m->d_qfull, m->d_k, m->d_v,
                                            (const float *)L->attn_q_norm.ptr, (const float *)L->attn_k_norm.ptr,
                                            m->d_q_rot, m->d_attn_gate, kc, vc, m->kv_type, pos0, N, Q4_RMS_EPS, st);
            q4_cuda_gqa_decode_gated_batch(m->d_q_rot, kc, vc, m->kv_type, m->d_attn_gate, m->d_attn_cat, m->d_attn_split, pos0, N, st);
            Q4_EXEC_GRAPH_BLOCK(m->g_v_attn_post[ni][l], st, {
                if (hd) q4_cuda_hadamard_strided(m->d_attn_cat, m->d_attn_cat, m->weights.d_hdmd_4096, 4096, 4096, 1024, N, st);
                q4_cuda_gemm_batch(L->attn_output.ptr, L->attn_output.type, m->d_attn_cat, m->d_block_out, Q4_D_MODEL, 4096, N, 1.0f, st);
                q4_cuda_hc_combine_batch(m->d_res_hc, m->d_block_out, m->d_lo_inj, 260, N, st);

                /* Sub-block B pre-NVMe: HC Mix + Router + Top8 */
                q4_cuda_hc_grouped_rmsnorm_batch(m->d_res_hc, (const float *)L->hc_ffn_norm.ptr, m->d_xn, N, Q4_RMS_EPS, st);
                q4_cuda_gemm_batch(L->hc_ffn_down_inject.ptr, L->hc_ffn_down_inject.type, m->d_xn, m->d_lo_inj, 260, Q4_HC_DIM, N, 0.25f, st);
                q4_cuda_silu_inplace_strided(m->d_lo_inj, Q4_HC_LOW_RANK, 260, N, st);
                if (hd) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, N, st);
                q4_cuda_gemm_batch_xstride(L->hc_ffn_up.ptr, L->hc_ffn_up.type, m->d_lo_inj, 260, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, N, 1.0f, st);
                q4_cuda_hc_pre_gated_mean_batch(m->d_xn, m->d_hc_gate, m->d_cur, N, st);
                q4_cuda_gemm_batch(L->ffn_gate_inp.ptr, L->ffn_gate_inp.type, m->d_cur, m->d_router_logits, Q4_N_EXPERTS, Q4_D_MODEL, N, 1.0f, st);
                q4_cuda_router_top8_batch(m->d_router_logits, m->d_top8_ids, m->d_top8_w, N, st);
            });
        }
        /* Fire ev_router IMMEDIATELY so Layer L's real NVMe misses launch with 0.000 ms delay! */
        cudaEventRecord(m->ev_router, st);

        /* Inter-layer lookahead for L+1 + Shared Expert captured in 1 CUDA Graph (overlapped with Layer L NVMe!) */
        const bool do_la = (m->lookahead_mode > 0 && l + 1 < Q4_N_LAYERS);
        Q4_EXEC_GRAPH_BLOCK(m->g_v_la_shexp[ni][l], st, {
            if (do_la) {
                const Q4LayerWeights *Ln = &m->weights.layers[l + 1];
                if (m->lookahead_mode == 1) {
                    q4_cuda_gemm_batch(Ln->ffn_gate_inp.ptr, Ln->ffn_gate_inp.type, m->d_cur, m->d_router_logits, Q4_N_EXPERTS, Q4_D_MODEL, N, 1.0f, st);
                } else {
                    q4_cuda_hc_grouped_rmsnorm_batch(m->d_res_hc, (const float *)Ln->hc_ffn_norm.ptr, m->d_xn, N, Q4_RMS_EPS, st);
                    q4_cuda_gemm_batch(Ln->hc_ffn_down_inject.ptr, Ln->hc_ffn_down_inject.type, m->d_xn, m->d_pf_lo_inj, 260, Q4_HC_DIM, N, 0.25f, st);
                    q4_cuda_silu_inplace_strided(m->d_pf_lo_inj, Q4_HC_LOW_RANK, 260, N, st);
                    if (hd) q4_cuda_hadamard_strided(m->d_pf_lo_inj, m->d_pf_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, 260, 256, N, st);
                    q4_cuda_gemm_batch_xstride(Ln->hc_ffn_up.ptr, Ln->hc_ffn_up.type, m->d_pf_lo_inj, 260, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, N, 1.0f, st);
                    q4_cuda_hc_pre_gated_mean_batch(m->d_xn, m->d_hc_gate, m->d_pf_cur, N, st);
                    q4_cuda_gemm_batch(Ln->ffn_gate_inp.ptr, Ln->ffn_gate_inp.type, m->d_pf_cur, m->d_router_logits, Q4_N_EXPERTS, Q4_D_MODEL, N, 1.0f, st);
                }
                q4_cuda_router_top8_batch(m->d_router_logits, m->d_pf_top8_ids, m->d_pf_top8_w, N, st);
            }

            q4_cuda_shexp_gate_batch((const float *)L->ffn_gate_inp_shexp.ptr, m->d_cur, m->d_shexp_gate, N, st);
            if (hd) q4_cuda_hadamard_strided(m->d_cur, m->d_cur, m->weights.d_hdmd_2048, Q4_D_MODEL, Q4_D_MODEL, 512, N, st);

            if (N == 2) {
                q4_cuda_expert_gate_up_swiglu_b2(L->ffn_gate_shexp.ptr, L->ffn_up_shexp.ptr, L->ffn_gate_shexp.type,
                                                 m->d_cur, m->d_cur + Q4_D_MODEL,
                                                 m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_SHEXP, Q4_D_FF_SHEXP, Q4_D_MODEL, st);
                if (hd) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, m->weights.d_hdmd_512, Q4_D_FF_SHEXP, Q4_D_FF_SHEXP, 512, 2, st);
                q4_cuda_expert_down_accum_b2(L->ffn_down_shexp.ptr, L->ffn_down_shexp.type,
                                             m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_SHEXP,
                                             m->d_ffn_out, m->d_ffn_out + Q4_D_MODEL,
                                             1.0f, 1.0f, m->d_shexp_gate, m->d_shexp_gate + 1, Q4_D_MODEL, Q4_D_FF_SHEXP, 1, st);
            } else {
                q4_cuda_expert_gate_up_swiglu_b3(L->ffn_gate_shexp.ptr, L->ffn_up_shexp.ptr, L->ffn_gate_shexp.type,
                                                 m->d_cur, m->d_cur + Q4_D_MODEL, m->d_cur + 2 * Q4_D_MODEL,
                                                 m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_SHEXP, m->d_ffn_mid + 2 * Q4_D_FF_SHEXP,
                                                 Q4_D_FF_SHEXP, Q4_D_MODEL, st);
                if (hd) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, m->weights.d_hdmd_512, Q4_D_FF_SHEXP, Q4_D_FF_SHEXP, 512, 3, st);
                q4_cuda_expert_down_accum_b3(L->ffn_down_shexp.ptr, L->ffn_down_shexp.type,
                                             m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_SHEXP, m->d_ffn_mid + 2 * Q4_D_FF_SHEXP,
                                             m->d_ffn_out, m->d_ffn_out + Q4_D_MODEL, m->d_ffn_out + 2 * Q4_D_MODEL,
                                             1.0f, 1.0f, 1.0f,
                                             m->d_shexp_gate, m->d_shexp_gate + 1, m->d_shexp_gate + 2,
                                             Q4_D_MODEL, Q4_D_FF_SHEXP, 1, st);
            }
        });
        if (do_la) cudaEventRecord(m->ev_pf_router, st);

        cudaEventSynchronize(m->ev_router);

        /* Build deduplicated expert union across N tokens (with optional Top-K / dynamic pruning!) */
        int32_t u_ids[Q4_MAX_BATCH_EXPERTS];
        uint8_t u_mask[Q4_MAX_BATCH_EXPERTS];
        float   u_w[Q4_MAX_BATCH_EXPERTS][3];
        int n_u = 0;

        for (int t = 0; t < N; t++) {
            int32_t p_ids[Q4_N_EXPERTS_USED];
            float   p_w[Q4_N_EXPERTS_USED];
            int na = prune_top8_weights(m->h_top8_ids + t * 8, m->h_top8_w + t * 8,
                                        m->active_experts, m->exp_min_ratio, p_ids, p_w);
            m->stat_exp_kept  += (uint64_t)na;
            m->stat_exp_calls += 1;
            for (int k = 0; k < na; k++) {
                int32_t eid = p_ids[k];
                float   ew  = p_w[k];
                int found = -1;
                for (int j = 0; j < n_u; j++) if (u_ids[j] == eid) { found = j; break; }
                if (found < 0) {
                    found = n_u++;
                    u_ids[found]  = eid;
                    u_mask[found] = 0;
                    u_w[found][0] = u_w[found][1] = u_w[found][2] = 0.0f;
                }
                u_mask[found] |= (uint8_t)(1U << t);
                u_w[found][t]  = ew;
            }
        }

        Q4LayerFetchPlan plan;
        q4_nvme_begin_layer_experts_n(&m->nvme, l, u_ids, n_u, &plan);

        /* Helper macro to dispatch 1, 2, or 3 tokens onto a ready expert slot with 1 LPDDR5 read! */
        #define DISPATCH_UNION_EXPERT(u_idx, s_idx) do { \
            int ekey = l * Q4_N_EXPERTS + u_ids[(u_idx)]; \
            const Q4ExpertRec *er = &m->weights.exp_recs[ekey]; \
            uint16_t d_type = m->nvme.exp_cache_down_type[ekey]; \
            const uint8_t *dp = (const uint8_t *)m->nvme.slots[(s_idx)].d_ptr; \
            uint8_t mk = u_mask[(u_idx)]; \
            if (mk == 7U) { \
                q4_cuda_expert_gate_up_swiglu_b3(dp + er->gate_off, dp + er->up_off, er->gate_type, \
                    m->d_cur, m->d_cur + Q4_D_MODEL, m->d_cur + 2 * Q4_D_MODEL, \
                    m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_EXP, m->d_ffn_mid + 2 * Q4_D_FF_EXP, Q4_D_FF_EXP, Q4_D_MODEL, st); \
                if (hd) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, m->weights.d_hdmd_512, Q4_D_FF_EXP, Q4_D_FF_EXP, 512, 3, st); \
                q4_cuda_expert_down_accum_b3(dp + er->down_off, d_type, \
                    m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_EXP, m->d_ffn_mid + 2 * Q4_D_FF_EXP, \
                    m->d_ffn_out, m->d_ffn_out + Q4_D_MODEL, m->d_ffn_out + 2 * Q4_D_MODEL, \
                    u_w[(u_idx)][0], u_w[(u_idx)][1], u_w[(u_idx)][2], NULL, NULL, NULL, Q4_D_MODEL, Q4_D_FF_EXP, 0, st); \
            } else if (mk == 3U || mk == 5U || mk == 6U) { \
                int ta = (mk & 1U) ? 0 : 1; \
                int tb = (mk & 4U) ? 2 : 1; \
                q4_cuda_expert_gate_up_swiglu_b2(dp + er->gate_off, dp + er->up_off, er->gate_type, \
                    m->d_cur + ta * Q4_D_MODEL, m->d_cur + tb * Q4_D_MODEL, \
                    m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_EXP, Q4_D_FF_EXP, Q4_D_MODEL, st); \
                if (hd) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, m->weights.d_hdmd_512, Q4_D_FF_EXP, Q4_D_FF_EXP, 512, 2, st); \
                q4_cuda_expert_down_accum_b2(dp + er->down_off, d_type, \
                    m->d_ffn_mid, m->d_ffn_mid + Q4_D_FF_EXP, \
                    m->d_ffn_out + ta * Q4_D_MODEL, m->d_ffn_out + tb * Q4_D_MODEL, \
                    u_w[(u_idx)][ta], u_w[(u_idx)][tb], NULL, NULL, Q4_D_MODEL, Q4_D_FF_EXP, 0, st); \
            } else { \
                int t1 = (mk == 1U) ? 0 : ((mk == 2U) ? 1 : 2); \
                q4_cuda_expert_gate_up_swiglu(dp + er->gate_off, dp + er->up_off, er->gate_type, \
                    m->d_cur + t1 * Q4_D_MODEL, m->d_ffn_mid, Q4_D_FF_EXP, Q4_D_MODEL, st); \
                if (hd) q4_cuda_hadamard_strided(m->d_ffn_mid, m->d_ffn_mid, m->weights.d_hdmd_512, Q4_D_FF_EXP, Q4_D_FF_EXP, 512, 1, st); \
                q4_cuda_expert_down_accum(dp + er->down_off, d_type, \
                    m->d_ffn_mid, m->d_ffn_out + t1 * Q4_D_MODEL, u_w[(u_idx)][t1], NULL, Q4_D_MODEL, Q4_D_FF_EXP, 0, st); \
            } \
            q4_nvme_release_slot(&m->nvme, (s_idx), st); \
        } while (0)

        for (int u = 0; u < n_u; u++) {
            if (!plan.is_hit[u]) continue;
            DISPATCH_UNION_EXPERT(u, plan.slot_idx[u]);
        }

        /* Helper macro to collect sorted lookahead candidates and launch non-blocking L+1 prefetch */
        #define LAUNCH_LOOKAHEAD_NEXT() do { \
            cudaEventSynchronize(m->ev_pf_router); \
            int32_t pf_u_ids[Q4_MAX_BATCH_EXPERTS]; \
            float   pf_u_w[Q4_MAX_BATCH_EXPERTS]; \
            int n_pf_u = 0; \
            for (int t = 0; t < N; t++) { \
                const int32_t *pids = m->h_pf_top8_ids + t * 8; \
                const float   *pw   = m->h_pf_top8_w   + t * 8; \
                for (int k = 0; k < m->active_experts; k++) { \
                    int32_t eid = pids[k]; \
                    int fnd = -1; \
                    for (int j = 0; j < n_pf_u; j++) if (pf_u_ids[j] == eid) { fnd = j; break; } \
                    if (fnd < 0 && n_pf_u < Q4_MAX_BATCH_EXPERTS) { \
                        pf_u_ids[n_pf_u] = eid; \
                        pf_u_w[n_pf_u]   = pw[k]; \
                        n_pf_u++; \
                    } else if (fnd >= 0) { \
                        pf_u_w[fnd] += pw[k]; \
                    } \
                } \
            } \
            for (int i = 1; i < n_pf_u; i++) { \
                int32_t ki = pf_u_ids[i]; float wi = pf_u_w[i]; int j = i - 1; \
                while (j >= 0 && pf_u_w[j] < wi) { pf_u_ids[j + 1] = pf_u_ids[j]; pf_u_w[j + 1] = pf_u_w[j]; j--; } \
                pf_u_ids[j + 1] = ki; pf_u_w[j + 1] = wi; \
            } \
            q4_nvme_prefetch_layer_n(&m->nvme, l + 1, pf_u_ids, n_pf_u, m->lookahead_max); \
        } while (0)

        if (do_la && plan.n_misses == 0) {
            LAUNCH_LOOKAHEAD_NEXT();
        }

        for (int m_i = 0; m_i < plan.n_misses; m_i++) {
            int u = q4_nvme_wait_next_miss(&m->nvme);
            if (u < 0) break;
            if (do_la && m_i + 1 == plan.n_misses) {
                LAUNCH_LOOKAHEAD_NEXT();
            }
            DISPATCH_UNION_EXPERT(u, plan.slot_idx[u]);
        }
        #undef LAUNCH_LOOKAHEAD_NEXT
        #undef DISPATCH_UNION_EXPERT

        q4_cuda_hc_combine_batch(m->d_res_hc, m->d_ffn_out, m->d_lo_inj, 260, N, st);
    }

    Q4_EXEC_GRAPH_BLOCK(m->g_v_out_head[ni], st, {
        for (int t = 0; t < N; t++) {
            cudaMemcpyAsync(m->d_h_nextn[t], m->d_res_hc + t * Q4_HC_DIM, Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }

        /* Final Output HC Mix + Fused B=2 / B=3 LM Head (Q6_K or Split U81_1+U27_1) */
        q4_cuda_hc_grouped_rmsnorm_batch(m->d_res_hc, (const float *)m->weights.output_hc_norm.ptr, m->d_xn, N, Q4_RMS_EPS, st);
        q4_cuda_gemm_batch(m->weights.output_hc_down.ptr, m->weights.output_hc_down.type, m->d_xn, m->d_lo_inj, Q4_HC_LOW_RANK, Q4_HC_DIM, N, 0.25f, st);
        q4_cuda_silu_inplace_strided(m->d_lo_inj, Q4_HC_LOW_RANK, Q4_HC_LOW_RANK, N, st);
        if (hd) q4_cuda_hadamard_strided(m->d_lo_inj, m->d_lo_inj, m->weights.d_hdmd_256, Q4_HC_LOW_RANK, Q4_HC_LOW_RANK, 256, N, st);
        q4_cuda_gemm_batch(m->weights.output_hc_up.ptr, m->weights.output_hc_up.type, m->d_lo_inj, m->d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, N, 1.0f, st);
        q4_cuda_hc_pre_gated_mean_batch(m->d_xn, m->d_hc_gate, m->d_cur, N, st);

        if (N == 2) {
            run_lm_head_b2(m, m->d_cur, m->d_cur + Q4_D_MODEL, m->d_logits[0], m->d_logits[1], st);
        } else {
            run_lm_head_b3(m, m->d_cur, m->d_cur + Q4_D_MODEL, m->d_cur + 2 * Q4_D_MODEL,
                           m->d_logits[0], m->d_logits[1], m->d_logits[2], st);
        }
    });

    cudaStreamSynchronize(st);
    return 0;
}

int q4_model_forward_pair(Q4Model *m, int32_t tok0, int32_t tok1,
                          const float **out_logits0, const float **out_logits1) {
    int32_t toks[2] = { tok0, tok1 };
    if (run_verify_n(m, toks, 2) != 0) return -1;
    *out_logits0 = m->h_logits[0];
    *out_logits1 = m->h_logits[1];
    return 0;
}

int q4_model_forward_triple(Q4Model *m, int32_t tok0, int32_t tok1, int32_t tok2,
                            const float **out_logits0, const float **out_logits1,
                            const float **out_logits2) {
    int32_t toks[3] = { tok0, tok1, tok2 };
    if (run_verify_n(m, toks, 3) != 0) return -1;
    *out_logits0 = m->h_logits[0];
    *out_logits1 = m->h_logits[1];
    *out_logits2 = m->h_logits[2];
    return 0;
}

void q4_model_commit_verify(Q4Model *m, int n_drafts_accepted) {
    m->active_slot = (m->active_slot + n_drafts_accepted) % m->n_state_slots;
    m->cur_pos    += (1 + n_drafts_accepted);
}

/* ============================================================================
 * Fast Sampler (Greedy / Top-K / Top-P / Temperature / Repetition Penalty)
 * ============================================================================ */

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

typedef struct { int32_t id; float val; } Cand;

static int cmp_cand_desc(const void *a, const void *b) {
    float va = ((const Cand *)a)->val, vb = ((const Cand *)b)->val;
    return (vb > va) - (vb < va);
}

int32_t q4_sample_token(const float *logits, int vocab_size, Q4SampleParams *sp,
                        const int32_t *recent_tokens, int n_recent) {
    bool use_rep = (sp->repeat_penalty > 1.0001f && recent_tokens && n_recent > 0);
    int win = n_recent > 64 ? 64 : n_recent;

    if (sp->temperature <= 0.0f || sp->top_k == 1) {
        int32_t best_id = 0;
        float best_v = -1.0e30f;
        for (int i = 0; i < vocab_size; i++) {
            float v = logits[i];
            if (v <= best_v) continue;
            if (use_rep) {
                for (int r = 0; r < win; r++) {
                    if (recent_tokens[n_recent - 1 - r] == i) {
                        v = (v > 0.0f) ? (v / sp->repeat_penalty) : (v * sp->repeat_penalty);
                        break;
                    }
                }
            }
            if (v > best_v) { best_v = v; best_id = i; }
        }
        return best_id;
    }

    int K = (sp->top_k > 0 && sp->top_k <= 256) ? sp->top_k : 40;
    Cand top[256];
    for (int i = 0; i < K; i++) { top[i].id = -1; top[i].val = -1.0e30f; }
    float min_top = -1.0e30f;
    int   min_idx = 0;

    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i];
        if (v <= min_top) continue;
        if (use_rep) {
            for (int r = 0; r < win; r++) {
                if (recent_tokens[n_recent - 1 - r] == i) {
                    v = (v > 0.0f) ? (v / sp->repeat_penalty) : (v * sp->repeat_penalty);
                    break;
                }
            }
            if (v <= min_top) continue;
        }
        top[min_idx].id  = i;
        top[min_idx].val = v;
        min_top = top[0].val;
        min_idx = 0;
        for (int j = 1; j < K; j++) {
            if (top[j].val < min_top) { min_top = top[j].val; min_idx = j; }
        }
    }

    qsort(top, (size_t)K, sizeof(Cand), cmp_cand_desc);

    float inv_t = 1.0f / sp->temperature;
    float max_v = top[0].val;
    float sum_p = 0.0f;
    for (int i = 0; i < K; i++) {
        top[i].val = expf((top[i].val - max_v) * inv_t);
        sum_p += top[i].val;
    }

    float cum = 0.0f;
    int   n_keep = K;
    float p_cut = (sp->top_p > 0.0f && sp->top_p < 1.0f) ? (sp->top_p * sum_p) : sum_p;
    for (int i = 0; i < K; i++) {
        cum += top[i].val;
        if (cum >= p_cut) { n_keep = i + 1; break; }
    }

    float r = (float)((rng_next(&sp->rng_state) >> 11) * (1.0 / 9007199254740992.0)) * cum;
    float acc = 0.0f;
    for (int i = 0; i < n_keep; i++) {
        acc += top[i].val;
        if (acc >= r) return top[i].id;
    }
    return top[0].id;
}

/* ============================================================================
 * Unified Speculative Decode Step (MTP 0, 1, or 2)
 * ============================================================================ */

static inline bool q4_is_stop_id(const Q4Model *m, int32_t id) {
    return (id == (int32_t)m->weights.fhdr.eos_token_id ||
            id == Q4_TOK_IM_END ||
            id == Q4_TOK_PAD);
}

int q4_model_decode_step(Q4Model *m, int32_t *cur_tok, Q4SampleParams *sp,
                         int32_t *gen_hist, int n_gen, int max_rem_tokens,
                         Q4Telemetry *tel, int32_t out_emitted[3],
                         int *out_n_emitted, bool *out_hit_eos) {
    *out_n_emitted = 0;
    *out_hit_eos   = false;
    if (max_rem_tokens <= 0) return 0;

    if (m->mtp_draft_k == 0 || max_rem_tokens <= 1 || m->cur_pos + 2 > m->max_ctx) {
        const float *logits = q4_model_forward_token(m, *cur_tok, true);
        if (!logits) return -1;
        int32_t next_id = q4_sample_token(logits, Q4_VOCAB_SIZE, sp, gen_hist, n_gen);
        if (q4_is_stop_id(m, next_id)) { *out_hit_eos = true; return 0; }
        out_emitted[0] = next_id;
        *out_n_emitted = 1;
        *cur_tok       = next_id;
        return 0;
    }

    Q4SampleParams draft_sp = *sp;
    draft_sp.temperature = 0.0f;

    const int old_pos = m->cur_pos;

    if (m->mtp_draft_k == 1 || max_rem_tokens <= 2 || m->cur_pos + 3 > m->max_ctx) {
        const float *ml = q4_model_mtp_step(m, *cur_tok, m->d_h_pending, old_pos, true, false);
        if (!ml) return -1;
        int32_t t_draft = q4_sample_token(ml, Q4_VOCAB_SIZE, &draft_sp, gen_hist, n_gen);
        if (tel) { tel->mtp_steps++; tel->mtp_drafts++; }

        const float *l0 = NULL, *l1 = NULL;
        if (q4_model_forward_pair(m, *cur_tok, t_draft, &l0, &l1) != 0) return -1;

        int32_t t_real = q4_sample_token(l0, Q4_VOCAB_SIZE, sp, gen_hist, n_gen);
        if (t_real == t_draft) {
            if (tel) tel->mtp_accepted++;
            if (q4_is_stop_id(m, t_draft)) {
                q4_model_commit_verify(m, 0);
                q4_model_mtp_set_pending(m, 0);
                *out_hit_eos = true;
                return 0;
            }
            out_emitted[0] = t_draft;
            *out_n_emitted = 1;
            q4_model_commit_verify(m, 1);

            gen_hist[n_gen] = t_draft;
            int32_t t_bonus = q4_sample_token(l1, Q4_VOCAB_SIZE, sp, gen_hist, n_gen + 1);
            q4_model_mtp_step(m, t_draft, m->d_h_nextn[0], old_pos + 1, false, false);
            q4_model_mtp_set_pending(m, 1);

            if (q4_is_stop_id(m, t_bonus)) { *out_hit_eos = true; return 0; }
            out_emitted[1] = t_bonus;
            *out_n_emitted = 2;
            *cur_tok       = t_bonus;
            return 0;
        }

        q4_model_commit_verify(m, 0);
        q4_model_mtp_set_pending(m, 0);
        if (q4_is_stop_id(m, t_real)) { *out_hit_eos = true; return 0; }
        out_emitted[0] = t_real;
        *out_n_emitted = 1;
        *cur_tok       = t_real;
        return 0;
    }

    /* B=3 verification (2 chained drafts with blk.40) */
    const float *ml1 = q4_model_mtp_step(m, *cur_tok, m->d_h_pending, old_pos, true, true);
    if (!ml1) return -1;
    int32_t d1 = q4_sample_token(ml1, Q4_VOCAB_SIZE, &draft_sp, gen_hist, n_gen);

    gen_hist[n_gen] = d1;
    const float *ml2 = q4_model_mtp_step(m, d1, m->d_h_mtp_chain, old_pos + 1, true, false);
    if (!ml2) return -1;
    int32_t d2 = q4_sample_token(ml2, Q4_VOCAB_SIZE, &draft_sp, gen_hist, n_gen + 1);
    if (tel) { tel->mtp_steps++; tel->mtp_drafts += 2; }

    const float *l0 = NULL, *l1 = NULL, *l2 = NULL;
    if (q4_model_forward_triple(m, *cur_tok, d1, d2, &l0, &l1, &l2) != 0) return -1;

    int32_t r0 = q4_sample_token(l0, Q4_VOCAB_SIZE, sp, gen_hist, n_gen);
    if (r0 != d1) {
        q4_model_commit_verify(m, 0);
        q4_model_mtp_set_pending(m, 0);
        if (q4_is_stop_id(m, r0)) { *out_hit_eos = true; return 0; }
        out_emitted[0] = r0;
        *out_n_emitted = 1;
        *cur_tok       = r0;
        return 0;
    }

    if (tel) tel->mtp_accepted++;
    if (q4_is_stop_id(m, d1)) {
        q4_model_commit_verify(m, 0);
        q4_model_mtp_set_pending(m, 0);
        *out_hit_eos = true;
        return 0;
    }
    out_emitted[0] = d1;
    *out_n_emitted = 1;

    gen_hist[n_gen] = d1;
    int32_t r1 = q4_sample_token(l1, Q4_VOCAB_SIZE, sp, gen_hist, n_gen + 1);
    if (r1 != d2) {
        q4_model_commit_verify(m, 1);
        q4_model_mtp_step(m, d1, m->d_h_nextn[0], old_pos + 1, false, false);
        q4_model_mtp_set_pending(m, 1);
        if (q4_is_stop_id(m, r1)) { *out_hit_eos = true; return 0; }
        out_emitted[1] = r1;
        *out_n_emitted = 2;
        *cur_tok       = r1;
        return 0;
    }

    if (tel) tel->mtp_accepted++;
    if (q4_is_stop_id(m, d2)) {
        q4_model_commit_verify(m, 1);
        q4_model_mtp_step(m, d1, m->d_h_nextn[0], old_pos + 1, false, false);
        q4_model_mtp_set_pending(m, 1);
        *out_hit_eos = true;
        return 0;
    }
    out_emitted[1] = d2;
    *out_n_emitted = 2;
    q4_model_commit_verify(m, 2);

    gen_hist[n_gen + 1] = d2;
    int32_t bonus = q4_sample_token(l2, Q4_VOCAB_SIZE, sp, gen_hist, n_gen + 2);

    int32_t cu_toks[2] = { d1, d2 };
    cudaMemcpyAsync(m->d_h_mtp_in, m->d_h_nextn[0], Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, m->stream);
    cudaMemcpyAsync(m->d_h_mtp_in + Q4_HC_DIM, m->d_h_nextn[1], Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, m->stream);
    q4_model_mtp_prefill_chunk(m, cu_toks, m->d_h_mtp_in, old_pos + 1, 2);
    q4_model_mtp_set_pending(m, 2);

    if (q4_is_stop_id(m, bonus)) { *out_hit_eos = true; return 0; }
    out_emitted[2] = bonus;
    *out_n_emitted = 3;
    *cur_tok       = bonus;
    return 0;
}

/* ============================================================================
 * Real-Time Telemetry
 * ============================================================================ */

void q4_print_telemetry(const Q4Model *m, const Q4Telemetry *tel) {
    long rss_kb = 0, hwm_kb = 0;
    FILE *fp = fopen("/proc/self/status", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "VmRSS:", 6) == 0) sscanf(line + 6, "%ld", &rss_kb);
            if (strncmp(line, "VmHWM:", 6) == 0) sscanf(line + 6, "%ld", &hwm_kb);
        }
        fclose(fp);
    }

    long mem_tot_kb = 0, mem_avail_kb = 0;
    fp = fopen("/proc/meminfo", "r");
    if (fp) {
        char line[256];
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "MemTotal:",     9) == 0) sscanf(line + 9,  "%ld", &mem_tot_kb);
            if (strncmp(line, "MemAvailable:", 13)== 0) sscanf(line + 13, "%ld", &mem_avail_kb);
        }
        fclose(fp);
    }

    size_t cu_free = 0, cu_tot = 0;
    cudaMemGetInfo(&cu_free, &cu_tot);

    double prompt_tps = (tel->prompt_sec > 0.0) ? (double)tel->prompt_tokens / tel->prompt_sec : 0.0;
    double decode_tps = (tel->decode_sec > 0.0) ? (double)tel->decode_tokens / tel->decode_sec : 0.0;
    double decode_ms  = (tel->decode_tokens > 0) ? (tel->decode_sec * 1000.0 / (double)tel->decode_tokens) : 0.0;

    uint64_t tot_exp = tel->nvme_hits + tel->nvme_misses;
    double hit_pct = (tot_exp > 0) ? (100.0 * (double)tel->nvme_hits / (double)tot_exp) : 0.0;
    double avg_exp_ms = (tel->nvme_misses > 0) ? (tel->nvme_io_sum_s * 1000.0 / (double)tel->nvme_misses) : 0.0;
    double tot_toks = (double)(tel->prompt_tokens + tel->decode_tokens);
    double wait_ms_tok = (tot_toks > 0.0) ? (tel->nvme_wait_s * 1000.0 / tot_toks) : 0.0;
    double eff_nvme_mbs = (tel->nvme_io_sum_s > 0.0005) ? ((double)tel->nvme_bytes / tel->nvme_io_sum_s / 1e6) : 0.0;
    double ple_avg_ms = (tel->ple_batches > 0) ? (tel->ple_io_sum_s * 1000.0 / (double)tel->ple_batches) : 0.0;

    printf("\n==================== TELEMETRY %s (sm_87) ====================\n",
           m->weights.has_hadamard ? "T-QWEN4-35B-A3B TERNARY" : "QWEN4-35B-A3B Q3");
    double avg_exp = (tel->exp_calls_total > 0) ? ((double)tel->exp_kept_total / (double)tel->exp_calls_total) : (double)m->active_experts;
    printf("  Configuration    : ctx=%d | kv=%s | batch=%d | exp=%.2f/8 (max=%d, min_ratio=%.2f) | %s%s\n",
           m->max_ctx, m->kv_type == Q4_TYPE_Q8_0 ? "q8" : "fp16",
           m->prefill_batch, avg_exp, m->active_experts, m->exp_min_ratio,
           q4_nvme_backend_name(m->nvme.backend),
           m->use_cuda_graphs ? " | cuda_graphs" : "");
    printf("  Prompt Speed     : %4d tok in %7.1f ms  ->  %6.2f tok/s\n",
           tel->prompt_tokens, tel->prompt_sec * 1000.0, prompt_tps);
    printf("  Decode Speed     : %4d tok in %7.1f ms  ->  %6.2f tok/s  (%.1f ms/tok)\n",
           tel->decode_tokens, tel->decode_sec * 1000.0, decode_tps, decode_ms);
    if (tel->mtp_draft_k > 0) {
        double acc_pct = (tel->mtp_drafts > 0) ? (100.0 * (double)tel->mtp_accepted / (double)tel->mtp_drafts) : 0.0;
        double tok_per_step = (tel->mtp_steps > 0) ? (1.0 + (double)tel->mtp_accepted / (double)tel->mtp_steps) : 1.0;
        printf("  MTP (blk.40 K=%d) : %d/%d drafts accepted (%5.1f%%) | %.2f tok/step B=%d\n",
               tel->mtp_draft_k, tel->mtp_accepted, tel->mtp_drafts, acc_pct, tok_per_step, tel->mtp_draft_k + 1);
    }
    printf("  Process RAM      : VmRSS = %.2f GiB (%.0f MiB) | Peak VmHWM = %.2f GiB\n",
           rss_kb / (1024.0 * 1024.0), rss_kb / 1024.0, hwm_kb / (1024.0 * 1024.0));
    printf("  System/CUDA RAM  : Sys Used = %.2f / %.2f GiB (Free %.2f GiB) | CUDA Free = %.2f GiB\n",
           (mem_tot_kb - mem_avail_kb) / (1024.0 * 1024.0), mem_tot_kb / (1024.0 * 1024.0),
           mem_avail_kb / (1024.0 * 1024.0), (double)cu_free / (1024.0 * 1024.0 * 1024.0));
    printf("  NVMe Experts     : Hit-Rate = %5.1f%% (%llu hits / %llu misses, cache=%d slots, down=%dbit, %s%s)\n",
           hit_pct, (unsigned long long)tel->nvme_hits, (unsigned long long)tel->nvme_misses,
           m->nvme.n_slots, m->nvme.down_bits, m->nvme.use_slru ? "SLRU+LFU" : "LRU",
           m->nvme.prewarmed_slots > 0 ? ", pre-warm" : "");
    printf("  NVMe Latency/BW  : %.1f MiB read | %.3f ms/exp (%.0f MB/s) | max_batch=%.2f ms | exposed=%.1f ms/tok\n",
           (double)tel->nvme_bytes / (1024.0 * 1024.0), avg_exp_ms, eff_nvme_mbs,
           tel->nvme_max_batch_ms, wait_ms_tok);
    printf("  NVMe PLE Shard 2 : %llu lookups (16x4KB each) | %.3f ms/tok in background (0 ms exposed)\n",
           (unsigned long long)tel->ple_batches, ple_avg_ms);
    if (m->weights.stream_token_embd) {
        uint64_t te = tel->embd_hits + tel->embd_misses;
        double e_pct = (te > 0) ? (100.0 * (double)tel->embd_hits / (double)te) : 0.0;
        printf("  NVMe token_embd  : 0 MiB RAM (freed %.1f MiB) | %llu hits / %llu reads (%4.1f%%) | %.2f ms total\n",
               (double)m->weights.fhdr.tok_embd_nbytes / (1024.0 * 1024.0),
               (unsigned long long)tel->embd_hits, (unsigned long long)tel->embd_misses, e_pct,
               tel->embd_io_s * 1000.0);
    }
    if (m->lookahead_mode > 0) {
        double pf_prec = (tel->pf_issued > 0) ? (100.0 * (double)tel->pf_used / (double)tel->pf_issued) : 0.0;
        printf("  Router Lookahead : mode=%d (max=%d) | %llu/%llu useful (%4.1f%%) | %llu ready-0ms + %llu joined | %llu cancel\n",
               m->lookahead_mode, m->lookahead_max,
               (unsigned long long)tel->pf_used, (unsigned long long)tel->pf_issued, pf_prec,
               (unsigned long long)tel->pf_ready_hits, (unsigned long long)tel->pf_joined,
               (unsigned long long)tel->pf_cancelled);
    }
    printf("==========================================================================\n");
}
