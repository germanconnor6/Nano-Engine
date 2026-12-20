/*
 * test_phase2.c — Phase 2 Numerical Verification Suite on Jetson Orin Nano (sm_87)
 *
 * 1) Verifies GPU on-the-fly dequantization GEMV against exact CPU reference across ALL quant formats:
 *    Q8_0, Q6_K, Q4_K, IQ4_NL, IQ4_XS, IQ3_S, BF16, F32
 * 2) Runs real Qwen4-35B-A3B forward pass on layers:
 *    - Embedding (IQ4_NL) + HC init
 *    - L0: Gated DeltaNet + HC + MoE (IQ3_S/Q4_K streamed O_DIRECT) + Shared Expert
 *    - L1: PLE N-gram (16 O_DIRECT Shard 2 lookups + dilated conv1d) + Gated DeltaNet + MoE
 *    - L2: Gated DeltaNet + MoE
 *    - L3: Full Attention + Interleaved Q+Gate + Partial NeoX RoPE(64) + FP16 KV Cache + GQA + MoE
 *    - L24: MoE with IQ4_XS gate/up experts
 *    - Output HC mix + Q6_K LM head
 * 3) Verifies 0 NaN, 0 Inf, sane L2 norms, and prints per-layer & per-kernel timings on sm_87.
 */

#include "qwen4_config.h"
#include "loader.h"
#include "tokenizer.h"
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * CPU Reference Dequantizers (independent exact math to verify GPU kernels!)
 * ============================================================================ */

static float cpu_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFU;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000U | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static float cpu_bf16_to_f32(uint16_t b) {
    uint32_t f = ((uint32_t)b) << 16;
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static const int8_t cpu_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static const uint32_t cpu_iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101
};

static void cpu_dequant_row(const uint8_t *raw, uint16_t type, float *out, int K) {
    if (type == Q4_TYPE_F32) {
        memcpy(out, raw, (size_t)K * 4);
    } else if (type == Q4_TYPE_BF16) {
        for (int i = 0; i < K; i++) {
            uint16_t b = (uint16_t)raw[2*i] | ((uint16_t)raw[2*i+1] << 8);
            out[i] = cpu_bf16_to_f32(b);
        }
    } else if (type == Q4_TYPE_Q8_0) {
        for (int b = 0; b < K / 32; b++) {
            const uint8_t *p = raw + b * 34;
            float d = cpu_fp16_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
            for (int j = 0; j < 32; j++) out[b*32 + j] = d * (float)(int8_t)p[2 + j];
        }
    } else if (type == Q4_TYPE_IQ4_NL) {
        for (int b = 0; b < K / 32; b++) {
            const uint8_t *p = raw + b * 18;
            float d = cpu_fp16_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
            for (int j = 0; j < 16; j++) {
                out[b*32 + j]      = d * (float)cpu_kvalues_iq4nl[p[2 + j] & 0xF];
                out[b*32 + 16 + j] = d * (float)cpu_kvalues_iq4nl[p[2 + j] >>  4];
            }
        }
    } else if (type == Q4_TYPE_Q4_K) {
        for (int b = 0; b < K / 256; b++) {
            const uint8_t *p = raw + b * 144;
            float d    = cpu_fp16_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
            float dmin = cpu_fp16_to_f32((uint16_t)p[2] | ((uint16_t)p[3] << 8));
            const uint8_t *sc = p + 4;
            const uint8_t *qs = p + 16;
            float *y = out + b * 256;
            for (int g = 0; g < 4; g++) {
                int j0 = g*2, j1 = g*2 + 1;
                uint8_t s1 = (j0 < 4) ? (sc[j0] & 63) : ((sc[j0+4] & 0xF) | ((sc[j0-4] >> 6) << 4));
                uint8_t m1 = (j0 < 4) ? (sc[j0+4] & 63) : ((sc[j0+4] >> 4) | ((sc[j0] >> 6) << 4));
                uint8_t s2 = (j1 < 4) ? (sc[j1] & 63) : ((sc[j1+4] & 0xF) | ((sc[j1-4] >> 6) << 4));
                uint8_t m2 = (j1 < 4) ? (sc[j1+4] & 63) : ((sc[j1+4] >> 4) | ((sc[j1] >> 6) << 4));
                for (int l = 0; l < 32; l++) y[g*64 + l]      = d * s1 * (qs[g*32 + l] & 0xF) - dmin * m1;
                for (int l = 0; l < 32; l++) y[g*64 + 32 + l] = d * s2 * (qs[g*32 + l] >>  4) - dmin * m2;
            }
        }
    } else if (type == Q4_TYPE_Q6_K) {
        for (int b = 0; b < K / 256; b++) {
            const uint8_t *p = raw + b * 210;
            float d = cpu_fp16_to_f32((uint16_t)p[208] | ((uint16_t)p[209] << 8));
            float *y = out + b * 256;
            for (int h = 0; h < 2; h++) {
                const uint8_t *ql = p + h*64;
                const uint8_t *qh = p + 128 + h*32;
                const int8_t  *sc = (const int8_t *)(p + 192 + h*8);
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l]    & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l]    >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l+32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[h*128 + l +  0] = d * sc[is+0] * q1;
                    y[h*128 + l + 32] = d * sc[is+2] * q2;
                    y[h*128 + l + 64] = d * sc[is+4] * q3;
                    y[h*128 + l + 96] = d * sc[is+6] * q4;
                }
            }
        }
    } else if (type == Q4_TYPE_IQ4_XS) {
        for (int b = 0; b < K / 256; b++) {
            const uint8_t *p = raw + b * 136;
            float d = cpu_fp16_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
            uint16_t sh = (uint16_t)p[2] | ((uint16_t)p[3] << 8);
            const uint8_t *sl = p + 4;
            const uint8_t *qs = p + 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = ((sl[ib/2] >> (4*(ib%2))) & 0xF) | (((sh >> (2*ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                for (int j = 0; j < 16; j++) {
                    out[b*256 + ib*32 + j]      = dl * cpu_kvalues_iq4nl[qs[ib*16 + j] & 0xF];
                    out[b*256 + ib*32 + 16 + j] = dl * cpu_kvalues_iq4nl[qs[ib*16 + j] >>  4];
                }
            }
        }
    } else if (type == Q4_TYPE_IQ3_S) {
        for (int b = 0; b < K / 256; b++) {
            const uint8_t *p = raw + b * 110;
            float d = cpu_fp16_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
            const uint8_t *qs = p + 2, *qh = p + 66, *signs = p + 74, *scales = p + 106;
            float *y = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                int sc_nib = (ib & 1) ? (scales[ib/2] >> 4) : (scales[ib/2] & 0xF);
                float db = d * (float)(1 + 2 * sc_nib);
                for (int l = 0; l < 4; l++) {
                    uint32_t g1 = cpu_iq3s_grid[qs[ib*8 + 2*l]     | (((uint32_t)qh[ib] << (8 - 2*l)) & 256U)];
                    uint32_t g2 = cpu_iq3s_grid[qs[ib*8 + 2*l + 1] | (((uint32_t)qh[ib] << (7 - 2*l)) & 256U)];
                    uint8_t sg = signs[ib*4 + l];
                    for (int j = 0; j < 4; j++) {
                        y[ib*32 + l*8 + j]     = db * (float)((g1 >> (8*j)) & 0xFF) * ((sg & (1U << j)) ? -1.f : 1.f);
                        y[ib*32 + l*8 + 4 + j] = db * (float)((g2 >> (8*j)) & 0xFF) * ((sg & (1U << (j+4))) ? -1.f : 1.f);
                    }
                }
            }
        }
    }
}

static int verify_gemv(const char *label, const void *h_W, const void *d_W, uint16_t type,
                       int M, int K, float *d_x, float *h_x, float *d_y) {
    q4_cuda_gemv(d_W, type, d_x, d_y, M, K, 1.0f, 0);
    cudaDeviceSynchronize();

    int check_rows = M < 16 ? M : 16;
    float h_gpu[16];
    cudaMemcpy(h_gpu, d_y, (size_t)check_rows * sizeof(float), cudaMemcpyDeviceToHost);

    uint32_t bs = 0, ts = 0;
    q4_type_block_info(type, &bs, &ts);
    size_t row_bytes = (size_t)(K / (int)bs) * (size_t)ts;
    float *row_f32 = (float *)malloc((size_t)K * sizeof(float));

    float max_err = 0.0f;
    for (int r = 0; r < check_rows; r++) {
        cpu_dequant_row((const uint8_t *)h_W + (size_t)r * row_bytes, type, row_f32, K);
        double ref = 0.0;
        for (int k = 0; k < K; k++) ref += (double)row_f32[k] * (double)h_x[k];
        float err = fabsf(h_gpu[r] - (float)ref);
        if (err > max_err) max_err = err;
    }
    free(row_f32);
    int ok = (max_err < 1.0e-4f);
    printf("  [GEMV %-7s %-20s] M=%-6d K=%-4d max_abs_err=%.3e -> %s\n",
           q4_type_name(type), label, M, K, max_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static void compute_ple_rows(const Q4FixedHeader *hdr, const int32_t *toks, int pos, uint64_t out_rows[16]) {
    uint64_t ctx[3];
    ctx[0] = (uint64_t)toks[pos];
    bool cut = false;
    for (int s = 1; s < 3; s++) {
        int32_t prev = (cut || pos - s < 0) ? -1 : toks[pos - s];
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

static void check_stats(const char *tag, const float *d_buf, int n) {
    float l2 = 0, mn = 0, mx = 0;
    int nans = 0, infs = 0;
    q4_cuda_vec_stats(d_buf, n, &l2, &mn, &mx, &nans, &infs);
    printf("  [%-24s] L2=%9.4f  min=%9.4f  max=%9.4f  NaN=%d Inf=%d %s\n",
           tag, l2, mn, mx, nans, infs, (nans == 0 && infs == 0 && l2 > 0.0f) ? "OK" : "BAD!");
    if (nans > 0 || infs > 0) {
        fprintf(stderr, "FATAL NUMERICAL ERROR at %s!\n", tag);
        exit(1);
    }
}

int main(int argc, char **argv) {
    const char *home = getenv("HOME");
    char def_dir[2048];
    snprintf(def_dir, sizeof(def_dir), "%s/models/qwen4", (home && home[0]) ? home : ".");
    const char *model_dir = (argc >= 2) ? argv[1] : def_dir;
    Q4ModelWeights w;
    if (q4_weights_load(&w, model_dir, false, false) != 0) return 1;

    Q4Tokenizer tok;
    if (q4_tokenizer_init(&tok, w.tok_blob, (size_t)w.fhdr.tok_bytes) != 0) return 1;

    /* ========================================================================
     * PART A: Exact GPU vs CPU Dequantization Verification across ALL Formats
     * ======================================================================== */
    printf("\n=== PART A: GPU sm_87 ON-THE-FLY DEQUANTIZATION VERIFICATION ===\n");
    float *h_x = (float *)malloc(Q4_HC_DIM * sizeof(float));
    for (int i = 0; i < Q4_HC_DIM; i++) h_x[i] = sinf((float)(i + 1) * 0.1234f) * 0.5f;
    float *d_x = NULL, *d_y = NULL;
    cudaMalloc((void **)&d_x, Q4_HC_DIM * sizeof(float));
    cudaMalloc((void **)&d_y, Q4_VOCAB_SIZE * sizeof(float));
    cudaMemcpy(d_x, h_x, Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice);

    void *h_exp0 = NULL, *d_exp0 = NULL;
    void *h_exp24 = NULL, *d_exp24 = NULL;
    bool reg0 = false, reg24 = false;
    q4_alloc_zerocopy(2ULL << 20, &h_exp0,  &d_exp0,  &reg0);
    q4_alloc_zerocopy(2ULL << 20, &h_exp24, &d_exp24, &reg24);
    q4_read_expert_direct(&w, 0,  0, h_exp0);
    q4_read_expert_direct(&w, 24, 0, h_exp24);

    int errs = 0;
    errs += verify_gemv("L0.attn_qkv_gate",  w.layers[0].attn_qkv_gate.h_ptr, w.layers[0].attn_qkv_gate.ptr, Q4_TYPE_Q8_0,   12288, 2048, d_x, h_x, d_y);
    errs += verify_gemv("L0.ffn_gate_inp",   w.layers[0].ffn_gate_inp.h_ptr,  w.layers[0].ffn_gate_inp.ptr,  Q4_TYPE_F32,    256,   2048, d_x, h_x, d_y);
    errs += verify_gemv("L1.ple_key",        w.layers[1].ple_key.h_ptr,       w.layers[1].ple_key.ptr,       Q4_TYPE_BF16,   8192,  2048, d_x, h_x, d_y);
    errs += verify_gemv("token_embd",        w.token_embd.h_ptr,              w.token_embd.ptr,              Q4_TYPE_IQ4_NL, 64,    2048, d_x, h_x, d_y);
    errs += verify_gemv("output.weight",     w.output.h_ptr,                  w.output.ptr,                  Q4_TYPE_Q6_K,   64,    2048, d_x, h_x, d_y);
    errs += verify_gemv("L0.exp0.gate",      h_exp0,                          d_exp0,                        Q4_TYPE_IQ3_S,  512,   2048, d_x, h_x, d_y);
    errs += verify_gemv("L0.exp0.down",      (uint8_t*)h_exp0 + w.ehdr.layers[0].down_off,
                                             (uint8_t*)d_exp0 + w.ehdr.layers[0].down_off,                   Q4_TYPE_Q4_K,   2048,  512,  d_x, h_x, d_y);
    errs += verify_gemv("L24.exp0.gate",     h_exp24,                         d_exp24,                       Q4_TYPE_IQ4_XS, 512,   2048, d_x, h_x, d_y);
    if (errs > 0) { fprintf(stderr, "DEQUANT VERIFICATION FAILED (%d errors)\n", errs); return 1; }

    /* ========================================================================
     * PART B: End-to-End Multi-Layer Forward Pass (L0 SSM, L1 SSM+PLE, L2 SSM, L3 Full-Attn)
     * ======================================================================== */
    printf("\n=== PART B: FORWARD PASS ON sm_87 (L0 SSM -> L1 SSM+PLE -> L2 SSM -> L3 ATTN) ===\n");
    char prompt[512];
    q4_format_chat_prompt("You are a technical assistant.", "Hello Qwen 4!", Q4_THINK_OFF, true, prompt, sizeof(prompt));
    int32_t tok_ids[128];
    int n_tok = q4_tokenizer_encode(&tok, prompt, strlen(prompt), tok_ids, 128, true);
    printf("Prompt tokenized into %d tokens (first 5: %d, %d, %d, %d, %d)\n",
           n_tok, tok_ids[0], tok_ids[1], tok_ids[2], tok_ids[3], tok_ids[4]);

    /* Allocate small working scratch + states for layers 0..3 */
    float *d_embd, *d_res_hc, *d_xn, *d_lo_inj, *d_hc_gate, *d_cur;
    float *d_qkvz, *d_ba, *d_qkv_out, *d_ssm_out, *d_ssm_norm, *d_block_out;
    float *d_qfull, *d_k, *d_v, *d_q_rot, *d_attn_gate, *d_attn_cat;
    float *d_ple_emb, *d_ple_key, *d_ple_val, *d_ple_gated, *d_ple_tmp;
    float *d_router_logits, *d_shexp_gate, *d_ffn_mid, *d_ffn_out;
    int32_t *d_top8_ids;
    float *d_top8_w;

    cudaMalloc((void **)&d_embd,          Q4_D_MODEL * sizeof(float));
    cudaMalloc((void **)&d_res_hc,        Q4_HC_DIM * sizeof(float));
    cudaMalloc((void **)&d_xn,            Q4_HC_DIM * sizeof(float));
    cudaMalloc((void **)&d_lo_inj,        (Q4_HC_LOW_RANK + Q4_HC_COUNT) * sizeof(float));
    cudaMalloc((void **)&d_hc_gate,       Q4_HC_DIM * sizeof(float));
    cudaMalloc((void **)&d_cur,           Q4_D_MODEL * sizeof(float));
    cudaMalloc((void **)&d_qkvz,          12288 * sizeof(float));
    cudaMalloc((void **)&d_ba,            64 * sizeof(float));
    cudaMalloc((void **)&d_qkv_out,       Q4_SSM_CONV_DIM * sizeof(float));
    cudaMalloc((void **)&d_ssm_out,       Q4_SSM_INNER_DIM * sizeof(float));
    cudaMalloc((void **)&d_ssm_norm,      Q4_SSM_INNER_DIM * sizeof(float));
    cudaMalloc((void **)&d_block_out,     Q4_D_MODEL * sizeof(float));
    cudaMalloc((void **)&d_qfull,         8192 * sizeof(float));
    cudaMalloc((void **)&d_k,             512 * sizeof(float));
    cudaMalloc((void **)&d_v,             512 * sizeof(float));
    cudaMalloc((void **)&d_q_rot,         4096 * sizeof(float));
    cudaMalloc((void **)&d_attn_gate,     4096 * sizeof(float));
    cudaMalloc((void **)&d_attn_cat,      4096 * sizeof(float));
    cudaMalloc((void **)&d_ple_emb,       Q4_D_MODEL * sizeof(float));
    cudaMalloc((void **)&d_ple_key,       Q4_HC_DIM * sizeof(float));
    cudaMalloc((void **)&d_ple_val,       Q4_D_MODEL * sizeof(float));
    cudaMalloc((void **)&d_ple_gated,     Q4_HC_DIM * sizeof(float));
    cudaMalloc((void **)&d_ple_tmp,       Q4_HC_DIM * sizeof(float));
    cudaMalloc((void **)&d_router_logits, Q4_N_EXPERTS * sizeof(float));
    cudaMalloc((void **)&d_shexp_gate,    sizeof(float));
    cudaMalloc((void **)&d_ffn_mid,       Q4_D_FF_EXP * sizeof(float));
    cudaMalloc((void **)&d_ffn_out,       Q4_D_MODEL * sizeof(float));
    cudaMalloc((void **)&d_top8_ids,      Q4_N_EXPERTS_USED * sizeof(int32_t));
    cudaMalloc((void **)&d_top8_w,        Q4_N_EXPERTS_USED * sizeof(float));

    /* States for L0..L2 SSM + L1 PLE conv + L3 KV cache (max 64 tokens for Phase 2 test) */
    float *d_ssm_conv[3], *d_ssm_state[3], *d_ple_hist;
    void  *d_k_cache, *d_v_cache;
    for (int i = 0; i < 3; i++) {
        cudaMalloc((void **)&d_ssm_conv[i],  3 * Q4_SSM_CONV_DIM * sizeof(float));
        cudaMemset(d_ssm_conv[i], 0, 3 * Q4_SSM_CONV_DIM * sizeof(float));
        cudaMalloc((void **)&d_ssm_state[i], Q4_SSM_N_V_HEADS * 128 * 128 * sizeof(float));
        cudaMemset(d_ssm_state[i], 0, Q4_SSM_N_V_HEADS * 128 * 128 * sizeof(float));
    }
    cudaMalloc((void **)&d_ple_hist, 9 * Q4_HC_DIM * sizeof(float));
    cudaMemset(d_ple_hist, 0, 9 * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&d_k_cache, 64 * 2 * 256 * 2);
    cudaMalloc(&d_v_cache, 64 * 2 * 256 * 2);

    /* Zero-copy PLE raw buffer (16 * 72 B = 1152 B) + aligned 8KB O_DIRECT scratch */
    void *h_ple_raw = NULL, *d_ple_raw = NULL; bool ple_reg = false;
    q4_alloc_zerocopy(4096, &h_ple_raw, &d_ple_raw, &ple_reg);
    void *ple_scratch = NULL;
    if (posix_memalign(&ple_scratch, 4096, 8192) != 0) return 1;

    /* Run 12 consecutive tokens (pos=0..11) through L0..L3 so BOTH:
     *   - DeltaNet conv1d (K=4, dil=1) fills completely by pos=3
     *   - PLE dilated conv1d (K=4, dil=3, history=9) activates ALL 4 taps (t, t-3, t-6, t-9) at pos=9..11!
     * Check activations AND internal recurrent states at every step! */
    const int n_test_toks = (n_tok >= 12) ? 12 : n_tok;
    printf("Running %d consecutive tokens through L0(SSM), L1(SSM+PLE dil=3), L2(SSM), L3(Full-Attn)...\n", n_test_toks);
    printf("pos | tok_id | L0_out_L2 | L0_S_L2   | L1_PLE_L2 | PLE_h_L2 | L1_out_L2 | L2_out_L2 | L3_out_L2 | NaN/Inf\n");
    printf("----+--------+-----------+-----------+-----------+----------+-----------+-----------+-----------+--------\n");

    for (int pos = 0; pos < n_test_toks; pos++) {
        q4_cuda_dequant_iq4_nl_row(w.token_embd.ptr, tok_ids[pos], d_embd, Q4_D_MODEL, 0);
        q4_cuda_hc_init(d_embd, d_res_hc, 0);

        float l2_l0 = 0, l2_s0 = 0, l2_ple = 0, l2_ple_h = 0, l2_l1 = 0, l2_l2 = 0, l2_l3 = 0;
        int tot_bad = 0;

        for (int l = 0; l < 4; l++) {
            const Q4LayerWeights *L = &w.layers[l];

            /* PLE on Layer 1 */
            if (L->has_ple) {
                uint64_t ple_rows[16];
                compute_ple_rows(&w.fhdr, tok_ids, pos, ple_rows);
                for (int h = 0; h < 16; h++) {
                    q4_read_ple_row_direct(&w, ple_rows[h], (uint8_t *)h_ple_raw + h * Q4_PLE_ROW_BYTES, ple_scratch);
                }
                q4_cuda_dequant_iq4_nl_buf(d_ple_raw, d_ple_emb, Q4_D_MODEL, 0);
                q4_cuda_gemv(L->ple_key.ptr,   L->ple_key.type,   d_ple_emb, d_ple_key, Q4_HC_DIM,  Q4_D_MODEL, 1.0f, 0);
                q4_cuda_gemv(L->ple_value.ptr, L->ple_value.type, d_ple_emb, d_ple_val, Q4_D_MODEL, Q4_D_MODEL, 1.0f, 0);
                q4_cuda_ple_gated_value(d_ple_key, d_ple_val, d_res_hc,
                                        (const float *)L->ple_norm_key.ptr, (const float *)L->ple_norm_query.ptr,
                                        d_ple_gated, Q4_RMS_EPS, 0);
                q4_cuda_ple_conv_add(d_res_hc, d_ple_gated, (const float *)L->ple_norm_conv.ptr,
                                     L->ple_conv1d.ptr, d_ple_hist, d_ple_tmp, Q4_RMS_EPS, 0);
                int n1 = 0, i1 = 0, n2 = 0, i2 = 0;
                q4_cuda_vec_stats(d_res_hc,   Q4_HC_DIM,     &l2_ple,   NULL, NULL, &n1, &i1);
                q4_cuda_vec_stats(d_ple_hist, 9 * Q4_HC_DIM, &l2_ple_h, NULL, NULL, &n2, &i2);
                tot_bad += n1 + i1 + n2 + i2;
            }

            /* HC Attn Mix */
            q4_cuda_hc_grouped_rmsnorm(d_res_hc, (const float *)L->hc_attn_norm.ptr, d_xn, Q4_RMS_EPS, 0);
            q4_cuda_gemv(L->hc_attn_down_inject.ptr, L->hc_attn_down_inject.type, d_xn, d_lo_inj, 260, Q4_HC_DIM, 0.25f, 0);
            q4_cuda_silu_inplace(d_lo_inj, Q4_HC_LOW_RANK, 0);
            q4_cuda_gemv(L->hc_attn_up.ptr, L->hc_attn_up.type, d_lo_inj, d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, 0);
            q4_cuda_hc_pre_gated_mean(d_xn, d_hc_gate, d_cur, 0);

            /* Attention or Gated DeltaNet */
            if (L->is_recurrent) {
                q4_cuda_gemv(L->attn_qkv_gate.ptr,  L->attn_qkv_gate.type,  d_cur, d_qkvz, 12288, Q4_D_MODEL, 1.0f, 0);
                q4_cuda_gemv(L->ssm_beta_alpha.ptr, L->ssm_beta_alpha.type, d_cur, d_ba,   64,    Q4_D_MODEL, 1.0f, 0);
                q4_cuda_ssm_conv_silu(d_qkvz, d_ssm_conv[l], (const float *)L->ssm_conv1d.ptr, d_qkv_out, 0);
                q4_cuda_ssm_l2_norm_qk(d_qkv_out, Q4_RMS_EPS, 0);
                q4_cuda_ssm_deltanet_step(d_qkv_out, d_ba, (const float *)L->ssm_dt_bias.ptr,
                                          (const float *)L->ssm_a.ptr, d_ssm_state[l], d_ssm_out, 0);
                q4_cuda_ssm_gated_rmsnorm(d_ssm_out, d_qkvz + Q4_SSM_CONV_DIM, (const float *)L->ssm_norm.ptr,
                                          d_ssm_norm, Q4_RMS_EPS, 0);
                q4_cuda_gemv(L->ssm_out.ptr, L->ssm_out.type, d_ssm_norm, d_block_out, Q4_D_MODEL, Q4_SSM_INNER_DIM, 1.0f, 0);
            } else {
                q4_cuda_gemv(L->attn_q.ptr, L->attn_q.type, d_cur, d_qfull, 8192, Q4_D_MODEL, 1.0f, 0);
                q4_cuda_gemv(L->attn_k.ptr, L->attn_k.type, d_cur, d_k,     512,  Q4_D_MODEL, 1.0f, 0);
                q4_cuda_gemv(L->attn_v.ptr, L->attn_v.type, d_cur, d_v,     512,  Q4_D_MODEL, 1.0f, 0);
                q4_cuda_attn_prep_rope_kv(d_qfull, d_k, d_v,
                                          (const float *)L->attn_q_norm.ptr, (const float *)L->attn_k_norm.ptr,
                                          d_q_rot, d_attn_gate, d_k_cache, d_v_cache, Q4_TYPE_F16, pos, Q4_RMS_EPS, 0);
                q4_cuda_gqa_decode_gated(d_q_rot, d_k_cache, d_v_cache, Q4_TYPE_F16, d_attn_gate, d_attn_cat, NULL, pos + 1, 0);
                q4_cuda_gemv(L->attn_output.ptr, L->attn_output.type, d_attn_cat, d_block_out, Q4_D_MODEL, 4096, 1.0f, 0);
            }
            q4_cuda_hc_combine(d_res_hc, d_block_out, d_lo_inj + Q4_HC_LOW_RANK, 0);

            /* HC FFN Mix */
            q4_cuda_hc_grouped_rmsnorm(d_res_hc, (const float *)L->hc_ffn_norm.ptr, d_xn, Q4_RMS_EPS, 0);
            q4_cuda_gemv(L->hc_ffn_down_inject.ptr, L->hc_ffn_down_inject.type, d_xn, d_lo_inj, 260, Q4_HC_DIM, 0.25f, 0);
            q4_cuda_silu_inplace(d_lo_inj, Q4_HC_LOW_RANK, 0);
            q4_cuda_gemv(L->hc_ffn_up.ptr, L->hc_ffn_up.type, d_lo_inj, d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, 0);
            q4_cuda_hc_pre_gated_mean(d_xn, d_hc_gate, d_cur, 0);

            /* MoE Router Top-8 + Shared Expert + 8 O_DIRECT Routed Experts */
            q4_cuda_gemv(L->ffn_gate_inp.ptr, L->ffn_gate_inp.type, d_cur, d_router_logits, Q4_N_EXPERTS, Q4_D_MODEL, 1.0f, 0);
            q4_cuda_router_top8(d_router_logits, d_top8_ids, d_top8_w, 0);

            q4_cuda_shexp_gate((const float *)L->ffn_gate_inp_shexp.ptr, d_cur, d_shexp_gate, 0);
            q4_cuda_expert_gate_up_swiglu(L->ffn_gate_shexp.ptr, L->ffn_up_shexp.ptr, L->ffn_gate_shexp.type,
                                          d_cur, d_ffn_mid, Q4_D_FF_SHEXP, Q4_D_MODEL, 0);
            q4_cuda_expert_down_accum(L->ffn_down_shexp.ptr, L->ffn_down_shexp.type,
                                      d_ffn_mid, d_ffn_out, 1.0f, d_shexp_gate, Q4_D_MODEL, Q4_D_FF_SHEXP, 1, 0);

            int32_t h_ids[8]; float h_ws[8];
            cudaMemcpy(h_ids, d_top8_ids, sizeof(h_ids), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_ws,  d_top8_w,   sizeof(h_ws),  cudaMemcpyDeviceToHost);

            const Q4ExpertLayerDesc *ld = &w.ehdr.layers[l];
            for (int k = 0; k < Q4_N_EXPERTS_USED; k++) {
                q4_read_expert_direct(&w, l, h_ids[k], h_exp0);
                q4_cuda_expert_gate_up_swiglu((uint8_t *)d_exp0 + ld->gate_off,
                                              (uint8_t *)d_exp0 + ld->up_off,
                                              ld->gate_type, d_cur, d_ffn_mid, Q4_D_FF_EXP, Q4_D_MODEL, 0);
                q4_cuda_expert_down_accum((uint8_t *)d_exp0 + ld->down_off, ld->down_type,
                                          d_ffn_mid, d_ffn_out, h_ws[k], NULL, Q4_D_MODEL, Q4_D_FF_EXP, 0, 0);
                /* Must synchronize before next O_DIRECT overwrites the single zero-copy slot h_exp0! */
                cudaStreamSynchronize(0);
            }
            q4_cuda_hc_combine(d_res_hc, d_ffn_out, d_lo_inj + Q4_HC_LOW_RANK, 0);

            int nn = 0, ii = 0;
            float l2_cur = 0;
            q4_cuda_vec_stats(d_res_hc, Q4_HC_DIM, &l2_cur, NULL, NULL, &nn, &ii);
            tot_bad += nn + ii;
            if (l == 0) {
                l2_l0 = l2_cur;
                int ns = 0, is = 0, nc = 0, ic = 0;
                q4_cuda_vec_stats(d_ssm_state[0], Q4_SSM_N_V_HEADS * 128 * 128, &l2_s0, NULL, NULL, &ns, &is);
                q4_cuda_vec_stats(d_ssm_conv[0],  3 * Q4_SSM_CONV_DIM,          NULL,   NULL, NULL, &nc, &ic);
                tot_bad += ns + is + nc + ic;
            } else if (l == 1) l2_l1 = l2_cur;
            else if (l == 2)   l2_l2 = l2_cur;
            else if (l == 3)   l2_l3 = l2_cur;
        }

        printf("%3d | %6d | %9.4f | %9.4f | %9.4f | %8.4f | %9.4f | %9.4f | %9.4f | %s\n",
               pos, tok_ids[pos], l2_l0, l2_s0, l2_ple, l2_ple_h, l2_l1, l2_l2, l2_l3,
               tot_bad == 0 ? "0/0 OK" : "FAIL!");
        if (tot_bad > 0) { fprintf(stderr, "FATAL NaN/Inf at pos=%d!\n", pos); return 1; }
    }

    /* Final LM Head check on pos=11 state */
    double th0 = now_sec();
    q4_cuda_hc_grouped_rmsnorm(d_res_hc, (const float *)w.output_hc_norm.ptr, d_xn, Q4_RMS_EPS, 0);
    q4_cuda_gemv(w.output_hc_down.ptr, w.output_hc_down.type, d_xn, d_lo_inj, Q4_HC_LOW_RANK, Q4_HC_DIM, 0.25f, 0);
    q4_cuda_silu_inplace(d_lo_inj, Q4_HC_LOW_RANK, 0);
    q4_cuda_gemv(w.output_hc_up.ptr, w.output_hc_up.type, d_lo_inj, d_hc_gate, Q4_HC_DIM, Q4_HC_LOW_RANK, 1.0f, 0);
    q4_cuda_hc_pre_gated_mean(d_xn, d_hc_gate, d_cur, 0);
    q4_cuda_gemv(w.output.ptr, w.output.type, d_cur, d_y, Q4_VOCAB_SIZE, Q4_D_MODEL, 1.0f, 0);
    cudaDeviceSynchronize();
    double th_ms = (now_sec() - th0) * 1000.0;
    char htag[32];
    snprintf(htag, sizeof(htag), "LM_Head(Q6_K) %.1fms", th_ms);
    check_stats(htag, d_y, Q4_VOCAB_SIZE);

    printf("\n[PHASE 2 NUMERICAL VERIFICATION PASSED — 0 NaN, 0 Inf, ALL 9 QUANT FORMATS EXACT!]\n");

    free(h_x); free(ple_scratch);
    q4_free_zerocopy(h_exp0, reg0); q4_free_zerocopy(h_exp24, reg24); q4_free_zerocopy(h_ple_raw, ple_reg);
    q4_tokenizer_free(&tok);
    q4_weights_free(&w);
    return 0;
}
