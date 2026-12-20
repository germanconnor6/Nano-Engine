#ifndef QWEN4_KERNELS_H
#define QWEN4_KERNELS_H

#include "qwen4_config.h"
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_MAX_PREFILL_BATCH   1024
#define Q4_PREFILL_MICRO_BATCH 128

/* Dequantize one row or batch from token_embd (IQ4_NL or U27_1) */
void q4_cuda_dequant_iq4_nl_row(const void *d_table, int row_idx, float *d_out,
                                int n_elems, cudaStream_t stream);
void q4_cuda_dequant_iq4_nl_batch(const void *d_table, const int32_t *d_tok_ids,
                                  float *d_out_batch, int B, int n_elems, cudaStream_t stream);
void q4_cuda_dequant_embd_row(const void *d_table, uint16_t w_type, int row_idx, float *d_out,
                              int n_elems, cudaStream_t stream);
void q4_cuda_dequant_embd_batch(const void *d_table, uint16_t w_type, const int32_t *d_tok_ids,
                                float *d_out_batch, int B, int n_elems, cudaStream_t stream);

/* Normalized Sylvester Walsh-Hadamard transform with explicit +/-1 signs (in-place or out-of-place) */
void q4_cuda_hadamard_strided(const float *d_in, float *d_out, const float *d_signs,
                              int dim, int stride, int block_size, int B, cudaStream_t stream);

/* Split LM Head (output_hi U81_1 + output_lo U27_1) with direct scatter via output_fwd_perm */
void q4_cuda_split_lm_head_b1(const void *d_W_hi, int n_hi, const void *d_W_lo, int n_lo,
                              const int32_t *d_fwd_perm, const float *d_x, float *d_y,
                              int K, cudaStream_t stream);
void q4_cuda_split_lm_head_b2(const void *d_W_hi, int n_hi, const void *d_W_lo, int n_lo,
                              const int32_t *d_fwd_perm, const float *d_x0, const float *d_x1,
                              float *d_y0, float *d_y1, int K, cudaStream_t stream);
void q4_cuda_split_lm_head_b3(const void *d_W_hi, int n_hi, const void *d_W_lo, int n_lo,
                              const int32_t *d_fwd_perm, const float *d_x0, const float *d_x1,
                              const float *d_x2, float *d_y0, float *d_y1, float *d_y2,
                              int K, cudaStream_t stream);

/* Dequantize a contiguous buffer of IQ4_NL blocks (e.g., 16 PLE rows = 2048 elems) */
void q4_cuda_dequant_iq4_nl_buf(const void *d_raw, float *d_out,
                                int n_elems, cudaStream_t stream);
void q4_cuda_dequant_iq4_nl_ple_batch(const void *d_raw_strided2k, float *d_out_batch,
                                      int B, cudaStream_t stream);

/* Initialize 4-stream HC residual from token embedding [2048] -> [4, 2048] */
void q4_cuda_hc_init(const float *d_embd, float *d_res_hc, cudaStream_t stream);
void q4_cuda_hc_init_batch(const float *d_embd_batch, float *d_res_hc_batch, int B, cudaStream_t stream);

/* On-the-fly dequantizing GEMV (B=1) / Fused B=2, B=3 / Batched Prefill GEMM (B=1..64) */
void q4_cuda_gemv(const void *d_W, uint16_t w_type, const float *d_x, float *d_y,
                  int M, int K, float scale, cudaStream_t stream);
void q4_cuda_gemv_b2(const void *d_W, uint16_t w_type, const float *d_x0, const float *d_x1,
                     float *d_y0, float *d_y1, int M, int K, float scale, cudaStream_t stream);
void q4_cuda_gemv_b3(const void *d_W, uint16_t w_type,
                     const float *d_x0, const float *d_x1, const float *d_x2,
                     float *d_y0, float *d_y1, float *d_y2,
                     int M, int K, float scale, cudaStream_t stream);
void q4_cuda_gemv_q6k_b2(const void *d_W, const float *d_x0, const float *d_x1,
                         float *d_y0, float *d_y1, int M, int K, float scale, cudaStream_t stream);
void q4_cuda_gemv_q6k_b3(const void *d_W, const float *d_x0, const float *d_x1, const float *d_x2,
                         float *d_y0, float *d_y1, float *d_y2,
                         int M, int K, float scale, cudaStream_t stream);
/* Row-major [B, x_stride] -> [B, M] quantized GEMM reading W ONCE from LPDDR5 (B <= 64) */
void q4_cuda_gemm_batch_xstride(const void *d_W, uint16_t w_type, const float *d_X, int x_stride,
                                float *d_Y, int M, int K, int B, float scale, cudaStream_t stream);
void q4_cuda_gemm_batch(const void *d_W, uint16_t w_type, const float *d_X, float *d_Y,
                        int M, int K, int B, float scale, cudaStream_t stream);

/* Hyper-Connections: grouped RMSNorm over 4 streams of 2048 */
void q4_cuda_hc_grouped_rmsnorm(const float *d_in, const float *d_gamma,
                                float *d_out, float eps, cudaStream_t stream);
void q4_cuda_hc_grouped_rmsnorm_batch(const float *d_in_batch, const float *d_gamma,
                                      float *d_out_batch, int B, float eps, cudaStream_t stream);

/* In-place SiLU activation (single & strided batch) */
void q4_cuda_silu_inplace(float *d_x, int n, cudaStream_t stream);
void q4_cuda_silu_inplace_strided(float *d_x, int n, int stride, int B, cudaStream_t stream);

/* Hyper-Connections: fused sigmoid gate + mean over 4 streams [8192] -> [2048] */
void q4_cuda_hc_pre_gated_mean(const float *d_xn, const float *d_gate,
                               float *d_mixed, cudaStream_t stream);
void q4_cuda_hc_pre_gated_mean_batch(const float *d_xn_batch, const float *d_gate_batch,
                                     float *d_mixed_batch, int B, cudaStream_t stream);

/* Hyper-Connections: residual combine res[c, i] += 2*sigmoid(inject[c]) * block_out[i] */
void q4_cuda_hc_combine(float *d_res_hc, const float *d_block_out,
                        const float *d_inject4, cudaStream_t stream);
void q4_cuda_hc_combine_batch(float *d_res_hc_batch, const float *d_block_out_batch,
                              const float *d_lo_inj_batch, int lo_stride, int B, cudaStream_t stream);

/* PLE Layer 1 */
void q4_cuda_ple_gated_value(const float *d_key, const float *d_val, const float *d_hidden,
                             const float *d_norm_key, const float *d_norm_query,
                             float *d_gated, float eps, cudaStream_t stream);
void q4_cuda_ple_gated_value_batch(const float *d_key_batch, const float *d_val_batch,
                                   const float *d_hidden_batch,
                                   const float *d_norm_key, const float *d_norm_query,
                                   float *d_gated_batch, int B, float eps, cudaStream_t stream);
void q4_cuda_ple_conv_add_io(float *d_res_hc, const float *d_gated,
                             const float *d_norm_conv, const void *d_conv_w_f16,
                             const float *d_ple_hist_in, float *d_ple_hist_out,
                             float *d_tmp_normed, float eps, cudaStream_t stream);
void q4_cuda_ple_conv_add(float *d_res_hc, const float *d_gated,
                          const float *d_norm_conv, const void *d_conv_w_f16,
                          float *d_ple_hist_9x8192, float *d_tmp_normed,
                          float eps, cudaStream_t stream);
void q4_cuda_ple_conv_add_batch(float *d_res_hc_batch, const float *d_gated_batch,
                                const float *d_norm_conv, const void *d_conv_w_f16,
                                float *d_ple_hist_9x8192, float *d_tmp_normed_batch,
                                int B, float eps, cudaStream_t stream);

/* Gated DeltaNet / Recurrent SSM (single, IO ping-pong, and register-resident batch!) */
void q4_cuda_ssm_conv_silu_io(const float *d_qkv_raw, const float *d_conv_in,
                              float *d_conv_out, const float *d_conv_w_f32,
                              float *d_qkv_out, cudaStream_t stream);
void q4_cuda_ssm_conv_silu(const float *d_qkv_raw, float *d_conv_state_3x8192,
                           const float *d_conv_w_f32, float *d_qkv_out, cudaStream_t stream);
void q4_cuda_ssm_conv_silu_batch(const float *d_qkvz_batch, float *d_conv_state_3x8192,
                                 const float *d_conv_w_f32, float *d_qkv_out_batch,
                                 int B, cudaStream_t stream);

void q4_cuda_ssm_l2_norm_qk(float *d_qkv_out, float eps, cudaStream_t stream);
void q4_cuda_ssm_l2_norm_qk_batch(float *d_qkv_out_batch, int B, float eps, cudaStream_t stream);

void q4_cuda_ssm_deltanet_step_io(const float *d_qkv, const float *d_ba,
                                  const float *d_dt_bias, const float *d_ssm_a,
                                  const float *d_state_in, float *d_state_out,
                                  float *d_out_32x128, cudaStream_t stream);
void q4_cuda_ssm_deltanet_step(const float *d_qkv, const float *d_ba,
                               const float *d_dt_bias, const float *d_ssm_a,
                               float *d_state_32x128x128, float *d_out_32x128,
                               cudaStream_t stream);
void q4_cuda_ssm_deltanet_step_batch(const float *d_qkv_batch, const float *d_ba_batch,
                                     const float *d_dt_bias, const float *d_ssm_a,
                                     float *d_state_32x128x128, float *d_out_batch,
                                     int B, cudaStream_t stream);

void q4_cuda_ssm_gated_rmsnorm(const float *d_in, const float *d_z,
                               const float *d_norm_w, float *d_out,
                               float eps, cudaStream_t stream);
void q4_cuda_ssm_gated_rmsnorm_batch(const float *d_in_batch, const float *d_qkvz_batch,
                                     const float *d_norm_w, float *d_out_batch,
                                     int B, float eps, cudaStream_t stream);

/* MTP blk.40 input preparation */
void q4_cuda_mtp_eh_prep(const float *d_embd, const float *d_h_prev,
                         const float *d_enorm, const float *d_hnorm,
                         float *d_eh_in_4x4096, float eps, cudaStream_t stream);
void q4_cuda_mtp_eh_prep_batch(const float *d_embd_batch, const float *d_h_batch,
                               const float *d_enorm, const float *d_hnorm,
                               float *d_eh_in_batch, int B, float eps, cudaStream_t stream);

/* Full Attention + Partial NeoX RoPE + Causal GQA (KV_F16 or KV_Q8_0 + Split-K FlashDecoding!) */
void q4_cuda_attn_prep_rope_kv(const float *d_qfull, const float *d_k_in, const float *d_v_in,
                               const float *d_q_norm, const float *d_k_norm,
                               float *d_q_out, float *d_gate_out,
                               void *d_k_cache, void *d_v_cache,
                               uint16_t kv_type, int pos, float eps, cudaStream_t stream);
void q4_cuda_attn_prep_rope_kv_batch(const float *d_qfull_batch, const float *d_k_batch,
                                     const float *d_v_batch,
                                     const float *d_q_norm, const float *d_k_norm,
                                     float *d_q_rot_batch, float *d_gate_batch,
                                     void *d_k_cache, void *d_v_cache,
                                     uint16_t kv_type, int pos0, int B, float eps, cudaStream_t stream);

void q4_cuda_gqa_decode_gated(const float *d_q, const void *d_k_cache, const void *d_v_cache,
                              uint16_t kv_type, const float *d_gate, float *d_out,
                              float *d_split_buf, int seq_len, cudaStream_t stream);
void q4_cuda_gqa_decode_gated_batch(const float *d_q_batch, const void *d_k_cache,
                                    const void *d_v_cache, uint16_t kv_type, const float *d_gate_batch,
                                    float *d_out_batch, float *d_split_buf,
                                    int pos0, int B, cudaStream_t stream);

/* MoE Router & Shared Expert Gate */
void q4_cuda_router_top8(const float *d_logits256, int32_t *d_top8_ids,
                         float *d_top8_weights, cudaStream_t stream);
void q4_cuda_router_top8_batch(const float *d_logits_batch, int32_t *d_top8_ids_batch,
                               float *d_top8_weights_batch, int B, cudaStream_t stream);

void q4_cuda_shexp_gate(const float *d_w, const float *d_x,
                        float *d_gate_out, cudaStream_t stream);
void q4_cuda_shexp_gate_batch(const float *d_w, const float *d_x_batch,
                              float *d_gate_out_batch, int B, cudaStream_t stream);

/* Expert FFN: B=1, B=2, B=3, Contiguous Batch (Shared Expert), and Indexed Batch (Routed Experts) */
void q4_cuda_expert_gate_up_swiglu(const void *d_W_gate, const void *d_W_up, uint16_t w_type,
                                   const float *d_x, float *d_mid,
                                   int d_ff, int d_in, cudaStream_t stream);
void q4_cuda_expert_down_accum(const void *d_W_down, uint16_t w_type,
                               const float *d_mid, float *d_out,
                               float host_scale, const float *d_dev_scale,
                               int d_out_dim, int d_ff, int zero_first,
                               cudaStream_t stream);

void q4_cuda_expert_gate_up_swiglu_b2(const void *d_W_gate, const void *d_W_up, uint16_t w_type,
                                      const float *d_x0, const float *d_x1,
                                      float *d_mid0, float *d_mid1,
                                      int d_ff, int d_in, cudaStream_t stream);
void q4_cuda_expert_down_accum_b2(const void *d_W_down, uint16_t w_type,
                                  const float *d_mid0, const float *d_mid1,
                                  float *d_out0, float *d_out1,
                                  float host_s0, float host_s1,
                                  const float *d_dev_s0, const float *d_dev_s1,
                                  int d_out_dim, int d_ff, int zero_first,
                                  cudaStream_t stream);

void q4_cuda_expert_gate_up_swiglu_b3(const void *d_W_gate, const void *d_W_up, uint16_t w_type,
                                      const float *d_x0, const float *d_x1, const float *d_x2,
                                      float *d_mid0, float *d_mid1, float *d_mid2,
                                      int d_ff, int d_in, cudaStream_t stream);
void q4_cuda_expert_down_accum_b3(const void *d_W_down, uint16_t w_type,
                                  const float *d_mid0, const float *d_mid1, const float *d_mid2,
                                  float *d_out0, float *d_out1, float *d_out2,
                                  float host_s0, float host_s1, float host_s2,
                                  const float *d_dev_s0, const float *d_dev_s1, const float *d_dev_s2,
                                  int d_out_dim, int d_ff, int zero_first,
                                  cudaStream_t stream);

/* Contiguous B-token Shared Expert (reads W_gate, W_up, W_down ONCE for all B tokens!) */
void q4_cuda_shexp_batch(const void *d_W_gate, const void *d_W_up, const void *d_W_down,
                         uint16_t gu_type, uint16_t down_type,
                         const float *d_x_batch, float *d_mid_batch, float *d_out_batch,
                         const float *d_dev_scales_batch, const float *d_hdmd_512,
                         int d_out_dim, int d_ff, int d_in,
                         int B, cudaStream_t stream);

/* Indexed m-token Routed Expert (reads expert ONCE for all m tokens in chunk that picked it!) */
void q4_cuda_expert_indexed_accum(const void *d_W_gate, const void *d_W_up, const void *d_W_down,
                                  uint16_t gu_type, uint16_t down_type,
                                  const float *d_x_batch, float *d_mid_batch, float *d_out_batch,
                                  const int32_t *d_tok_idx, const float *d_tok_w,
                                  const float *d_hdmd_512, int m,
                                  int d_out_dim, int d_ff, int d_in, cudaStream_t stream);

/* Utility: check buffer for NaN/Inf and compute L2 norm + min/max on GPU */
void q4_cuda_vec_stats(const float *d_x, int n, float *h_l2, float *h_min, float *h_max,
                       int *h_nan_cnt, int *h_inf_cnt);

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_KERNELS_H */
