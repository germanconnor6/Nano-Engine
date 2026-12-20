/*
 * kernels.cu — Bare-Metal CUDA C++ Kernels for Qwen4-35B-A3B on NVIDIA Jetson Orin Nano (sm_87)
 *
 * Zero external libraries (no cuBLAS, no cuDNN, no Thrust).
 * On-the-fly register dequantization for all 9 GGML types used in Qwen4-35B-A3B-UD-Q3_K_XL:
 *   F32, F16, BF16, Q8_0, Q6_K, Q4_K, IQ4_NL, IQ4_XS, IQ3_S
 */

#include "kernels.h"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>

using namespace nvcuda;

/* ============================================================================
 * Constant-memory lookup tables for IQ4_NL / IQ4_XS and IQ3_S (cached in 8KB L1C)
 * ============================================================================ */

__constant__ int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

/* Global read-only IQ3_S grid (avoids 32-way __constant__ warp serialization on sm_87!) */
__device__ const uint32_t g_iq3s_grid[512] = {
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

/* Exact bit-identical TernaryNet T3_2 scale grid (D[0]=0, D[k]=fp32(2^((k-328)/32))) */
__constant__ float c_t3_2_grid[256] = {
    0x0p+0f, 0x1.b7f770p-11f, 0x1.c199bep-11f, 0x1.cb720ep-11f, 0x1.d5818ep-11f, 0x1.dfc974p-11f,
    0x1.ea4afap-11f, 0x1.f50766p-11f, 0x1.000000p-10f, 0x1.059b0ep-10f, 0x1.0b5586p-10f, 0x1.11301ep-10f,
    0x1.172b84p-10f, 0x1.1d4874p-10f, 0x1.2387a6p-10f, 0x1.29e9e0p-10f, 0x1.306fe0p-10f, 0x1.371a74p-10f,
    0x1.3dea64p-10f, 0x1.44e086p-10f, 0x1.4bfdaep-10f, 0x1.5342b6p-10f, 0x1.5ab07ep-10f, 0x1.6247ecp-10f,
    0x1.6a09e6p-10f, 0x1.71f75ep-10f, 0x1.7a1148p-10f, 0x1.82589ap-10f, 0x1.8ace54p-10f, 0x1.93737cp-10f,
    0x1.9c4918p-10f, 0x1.a5503cp-10f, 0x1.ae89fap-10f, 0x1.b7f770p-10f, 0x1.c199bep-10f, 0x1.cb720ep-10f,
    0x1.d5818ep-10f, 0x1.dfc974p-10f, 0x1.ea4afap-10f, 0x1.f50766p-10f, 0x1.000000p-9f, 0x1.059b0ep-9f,
    0x1.0b5586p-9f, 0x1.11301ep-9f, 0x1.172b84p-9f, 0x1.1d4874p-9f, 0x1.2387a6p-9f, 0x1.29e9e0p-9f,
    0x1.306fe0p-9f, 0x1.371a74p-9f, 0x1.3dea64p-9f, 0x1.44e086p-9f, 0x1.4bfdaep-9f, 0x1.5342b6p-9f,
    0x1.5ab07ep-9f, 0x1.6247ecp-9f, 0x1.6a09e6p-9f, 0x1.71f75ep-9f, 0x1.7a1148p-9f, 0x1.82589ap-9f,
    0x1.8ace54p-9f, 0x1.93737cp-9f, 0x1.9c4918p-9f, 0x1.a5503cp-9f, 0x1.ae89fap-9f, 0x1.b7f770p-9f,
    0x1.c199bep-9f, 0x1.cb720ep-9f, 0x1.d5818ep-9f, 0x1.dfc974p-9f, 0x1.ea4afap-9f, 0x1.f50766p-9f,
    0x1.000000p-8f, 0x1.059b0ep-8f, 0x1.0b5586p-8f, 0x1.11301ep-8f, 0x1.172b84p-8f, 0x1.1d4874p-8f,
    0x1.2387a6p-8f, 0x1.29e9e0p-8f, 0x1.306fe0p-8f, 0x1.371a74p-8f, 0x1.3dea64p-8f, 0x1.44e086p-8f,
    0x1.4bfdaep-8f, 0x1.5342b6p-8f, 0x1.5ab07ep-8f, 0x1.6247ecp-8f, 0x1.6a09e6p-8f, 0x1.71f75ep-8f,
    0x1.7a1148p-8f, 0x1.82589ap-8f, 0x1.8ace54p-8f, 0x1.93737cp-8f, 0x1.9c4918p-8f, 0x1.a5503cp-8f,
    0x1.ae89fap-8f, 0x1.b7f770p-8f, 0x1.c199bep-8f, 0x1.cb720ep-8f, 0x1.d5818ep-8f, 0x1.dfc974p-8f,
    0x1.ea4afap-8f, 0x1.f50766p-8f, 0x1.000000p-7f, 0x1.059b0ep-7f, 0x1.0b5586p-7f, 0x1.11301ep-7f,
    0x1.172b84p-7f, 0x1.1d4874p-7f, 0x1.2387a6p-7f, 0x1.29e9e0p-7f, 0x1.306fe0p-7f, 0x1.371a74p-7f,
    0x1.3dea64p-7f, 0x1.44e086p-7f, 0x1.4bfdaep-7f, 0x1.5342b6p-7f, 0x1.5ab07ep-7f, 0x1.6247ecp-7f,
    0x1.6a09e6p-7f, 0x1.71f75ep-7f, 0x1.7a1148p-7f, 0x1.82589ap-7f, 0x1.8ace54p-7f, 0x1.93737cp-7f,
    0x1.9c4918p-7f, 0x1.a5503cp-7f, 0x1.ae89fap-7f, 0x1.b7f770p-7f, 0x1.c199bep-7f, 0x1.cb720ep-7f,
    0x1.d5818ep-7f, 0x1.dfc974p-7f, 0x1.ea4afap-7f, 0x1.f50766p-7f, 0x1.000000p-6f, 0x1.059b0ep-6f,
    0x1.0b5586p-6f, 0x1.11301ep-6f, 0x1.172b84p-6f, 0x1.1d4874p-6f, 0x1.2387a6p-6f, 0x1.29e9e0p-6f,
    0x1.306fe0p-6f, 0x1.371a74p-6f, 0x1.3dea64p-6f, 0x1.44e086p-6f, 0x1.4bfdaep-6f, 0x1.5342b6p-6f,
    0x1.5ab07ep-6f, 0x1.6247ecp-6f, 0x1.6a09e6p-6f, 0x1.71f75ep-6f, 0x1.7a1148p-6f, 0x1.82589ap-6f,
    0x1.8ace54p-6f, 0x1.93737cp-6f, 0x1.9c4918p-6f, 0x1.a5503cp-6f, 0x1.ae89fap-6f, 0x1.b7f770p-6f,
    0x1.c199bep-6f, 0x1.cb720ep-6f, 0x1.d5818ep-6f, 0x1.dfc974p-6f, 0x1.ea4afap-6f, 0x1.f50766p-6f,
    0x1.000000p-5f, 0x1.059b0ep-5f, 0x1.0b5586p-5f, 0x1.11301ep-5f, 0x1.172b84p-5f, 0x1.1d4874p-5f,
    0x1.2387a6p-5f, 0x1.29e9e0p-5f, 0x1.306fe0p-5f, 0x1.371a74p-5f, 0x1.3dea64p-5f, 0x1.44e086p-5f,
    0x1.4bfdaep-5f, 0x1.5342b6p-5f, 0x1.5ab07ep-5f, 0x1.6247ecp-5f, 0x1.6a09e6p-5f, 0x1.71f75ep-5f,
    0x1.7a1148p-5f, 0x1.82589ap-5f, 0x1.8ace54p-5f, 0x1.93737cp-5f, 0x1.9c4918p-5f, 0x1.a5503cp-5f,
    0x1.ae89fap-5f, 0x1.b7f770p-5f, 0x1.c199bep-5f, 0x1.cb720ep-5f, 0x1.d5818ep-5f, 0x1.dfc974p-5f,
    0x1.ea4afap-5f, 0x1.f50766p-5f, 0x1.000000p-4f, 0x1.059b0ep-4f, 0x1.0b5586p-4f, 0x1.11301ep-4f,
    0x1.172b84p-4f, 0x1.1d4874p-4f, 0x1.2387a6p-4f, 0x1.29e9e0p-4f, 0x1.306fe0p-4f, 0x1.371a74p-4f,
    0x1.3dea64p-4f, 0x1.44e086p-4f, 0x1.4bfdaep-4f, 0x1.5342b6p-4f, 0x1.5ab07ep-4f, 0x1.6247ecp-4f,
    0x1.6a09e6p-4f, 0x1.71f75ep-4f, 0x1.7a1148p-4f, 0x1.82589ap-4f, 0x1.8ace54p-4f, 0x1.93737cp-4f,
    0x1.9c4918p-4f, 0x1.a5503cp-4f, 0x1.ae89fap-4f, 0x1.b7f770p-4f, 0x1.c199bep-4f, 0x1.cb720ep-4f,
    0x1.d5818ep-4f, 0x1.dfc974p-4f, 0x1.ea4afap-4f, 0x1.f50766p-4f, 0x1.000000p-3f, 0x1.059b0ep-3f,
    0x1.0b5586p-3f, 0x1.11301ep-3f, 0x1.172b84p-3f, 0x1.1d4874p-3f, 0x1.2387a6p-3f, 0x1.29e9e0p-3f,
    0x1.306fe0p-3f, 0x1.371a74p-3f, 0x1.3dea64p-3f, 0x1.44e086p-3f, 0x1.4bfdaep-3f, 0x1.5342b6p-3f,
    0x1.5ab07ep-3f, 0x1.6247ecp-3f, 0x1.6a09e6p-3f, 0x1.71f75ep-3f, 0x1.7a1148p-3f, 0x1.82589ap-3f,
    0x1.8ace54p-3f, 0x1.93737cp-3f, 0x1.9c4918p-3f, 0x1.a5503cp-3f
};

__constant__ uint8_t c_pow3[5] = { 1, 3, 9, 27, 81 };

/* ============================================================================
 * Inline Device Helpers
 * ============================================================================ */

__device__ __forceinline__ float load_f16_u8(const uint8_t *p) {
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float load_bf16_u8(const uint8_t *p) {
    uint32_t bits = ((uint32_t)p[0] | ((uint32_t)p[1] << 8)) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFU, v, off));
    }
    return v;
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ void dev_get_scale_min_k4(int j, const uint8_t *q, uint8_t *sc, uint8_t *m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >>  4) | ((q[j]     >> 6) << 4);
    }
}

/* ============================================================================
 * Per-row warp dot-product primitives (1 warp = 32 lanes cooperates on 1 row)
 * ============================================================================ */

/* Vectorized Q8_0 dot product: 4 blocks (128 elems) in flight per warp using int32 + float4 LDG.E.128! */
__device__ __forceinline__ float dot_row_q8_0(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const int nb = K >> 5; /* K / 32 (always multiple of 8 in Qwen4: K in {256,512,2048,4096,8192}) */
    const int sub_b = lane >> 3; /* 0..3: 4 blocks processed concurrently by one warp */
    const int j     = lane & 7;  /* 0..7: 4 contiguous elements per lane */
    float acc = 0.0f;

    for (int b = sub_b; b < nb; b += 4) {
        const uint8_t *blk = row_ptr + (size_t)b * 34;
        float d = load_f16_u8(blk);
        const uint16_t *q16 = (const uint16_t *)(blk + 2 + (j << 2));
        uint32_t q4 = (uint32_t)q16[0] | ((uint32_t)q16[1] << 16);
        float4 xv = *(const float4 *)(x + (b << 5) + (j << 2));

        int8_t q0 = (int8_t)(q4);
        int8_t q1 = (int8_t)(q4 >> 8);
        int8_t q2 = (int8_t)(q4 >> 16);
        int8_t q3 = (int8_t)(q4 >> 24);
        float s = fmaf((float)q0, xv.x, fmaf((float)q1, xv.y, fmaf((float)q2, xv.z, (float)q3 * xv.w)));
        acc = fmaf(d, s, acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q4_k(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const int nb = K >> 8; /* K / 256 */
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 144;
        float d    = load_f16_u8(blk + 0);
        float dmin = load_f16_u8(blk + 2);
        const uint8_t *scales = blk + 4;
        const uint8_t *qs     = blk + 16;
        const int base = b << 8;

        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            dev_get_scale_min_k4(g * 2 + 0, scales, &sc1, &m1);
            dev_get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            uint8_t q = qs[g * 32 + lane];
            int idx = base + g * 64 + lane;
            acc = fmaf(fmaf(d1, (float)(q & 0xF), -min1), x[idx],      acc);
            acc = fmaf(fmaf(d2, (float)(q >>  4), -min2), x[idx + 32], acc);
        }
    }
    return warp_reduce_sum(acc);
}

/* Progressive Q4_K bit-plane decoders (3-bit MSB = 112 B/256, 2-bit MSB = 80 B/256):
 * 100% coalesced 32-byte per-warp loads, zero register spills! */
__device__ __forceinline__ float dot_row_q4_k_p3(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const int nb = K >> 8;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 112;
        float d    = load_f16_u8(blk + 0);
        float dmin = load_f16_u8(blk + 2);
        const uint8_t *scales = blk + 4;
        uint8_t p2l = blk[16 + lane];
        uint8_t p2h = blk[48 + lane];
        uint8_t p1  = blk[80 + lane];
        const int base = b << 8;

        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            dev_get_scale_min_k4(g * 2 + 0, scales, &sc1, &m1);
            dev_get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            int q1 = (int)(((p2l >> (2 * g)) & 3U) << 2) | (int)(((p1 >> g)       & 1U) << 1);
            int q2 = (int)(((p2h >> (2 * g)) & 3U) << 2) | (int)(((p1 >> (4 + g)) & 1U) << 1);
            int idx = base + g * 64 + lane;
            acc = fmaf(fmaf(d1, (float)q1 + 0.5f, -min1), x[idx],      acc);
            acc = fmaf(fmaf(d2, (float)q2 + 0.5f, -min2), x[idx + 32], acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q4_k_p2(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const int nb = K >> 8;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 80;
        float d    = load_f16_u8(blk + 0);
        float dmin = load_f16_u8(blk + 2);
        const uint8_t *scales = blk + 4;
        uint8_t p2l = blk[16 + lane];
        uint8_t p2h = blk[48 + lane];
        const int base = b << 8;

        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            dev_get_scale_min_k4(g * 2 + 0, scales, &sc1, &m1);
            dev_get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            float d2 = d * (float)sc2, min2 = dmin * (float)m2;
            int q1 = (int)(((p2l >> (2 * g)) & 3U) << 2);
            int q2 = (int)(((p2h >> (2 * g)) & 3U) << 2);
            int idx = base + g * 64 + lane;
            acc = fmaf(fmaf(d1, (float)q1 + 1.5f, -min1), x[idx],      acc);
            acc = fmaf(fmaf(d2, (float)q2 + 1.5f, -min2), x[idx + 32], acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_q6_k(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const int nb = K >> 8; /* K / 256 */
    float acc = 0.0f;
    const int is = lane >> 4; /* 0 or 1 */
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 210;
        float d = load_f16_u8(blk + 208);
        const int base = b << 8;

        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint8_t *ql = blk + h * 64;
            const uint8_t *qh = blk + 128 + h * 32;
            const int8_t  *sc = (const int8_t *)(blk + 192 + h * 8);
            uint8_t ql0 = ql[lane];
            uint8_t ql1 = ql[lane + 32];
            uint8_t qhv = qh[lane];
            int q1 = (int)((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32;
            int idx = base + h * 128 + lane;
            float s = (float)sc[is + 0] * (float)q1 * x[idx +  0]
                    + (float)sc[is + 2] * (float)q2 * x[idx + 32]
                    + (float)sc[is + 4] * (float)q3 * x[idx + 64]
                    + (float)sc[is + 6] * (float)q4 * x[idx + 96];
            acc = fmaf(d, s, acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ int iq4nl_lut_init(int lane) {
    return (int)c_kvalues_iq4nl[lane & 15];
}

__device__ __forceinline__ float iq4nl_shfl(int lut, int nib) {
    return (float)__shfl_sync(0xFFFFFFFFU, lut, nib);
}

__device__ __forceinline__ float dot_row_iq4_xs(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const int nb = K >> 8; /* K / 256 */
    float acc = 0.0f;
    const int j = lane & 15;
    const int sub = lane >> 4; /* 0 or 1 */
    const int lut = iq4nl_lut_init(lane);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 136;
        float d = load_f16_u8(blk + 0);
        uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        const uint8_t *scales_l = blk + 4;
        const uint8_t *qs       = blk + 8;
        const int base = b << 8;

        #pragma unroll
        for (int half = 0; half < 4; half++) {
            int ib = half * 2 + sub;
            int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) |
                     (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            uint8_t q = qs[ib * 16 + j];
            int idx = base + ib * 32 + j;
            float v0 = iq4nl_shfl(lut, q & 0xF);
            float v1 = iq4nl_shfl(lut, q >>  4);
            acc = fmaf(dl, v0 * x[idx] + v1 * x[idx + 16], acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_iq3_s(const uint8_t *row_ptr, const float * __restrict__ x,
                                               const uint32_t * __restrict__ grid, int K, int lane) {
    const int nb = K >> 8; /* K / 256 */
    float acc = 0.0f;
    const int ib = lane >> 2; /* 0..7 */
    const int l  = lane & 3;  /* 0..3 */
    const int sh1 = 8 - 2 * l;
    const int sh2 = 7 - 2 * l;

    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 110;
        float d = load_f16_u8(blk + 0);
        uint8_t sc_byte = blk[106 + (ib >> 1)];
        int sc_nib = (ib & 1) ? (sc_byte >> 4) : (sc_byte & 0xF);
        float db = d * (float)(1 + 2 * sc_nib);

        uint8_t qh_b = blk[66 + ib];
        uint8_t q0   = blk[2 + ib * 8 + 2 * l + 0];
        uint8_t q1   = blk[2 + ib * 8 + 2 * l + 1];
        uint8_t sgn  = blk[74 + ib * 4 + l];

        uint32_t g1 = grid[(uint32_t)q0 | (((uint32_t)qh_b << sh1) & 256U)];
        uint32_t g2 = grid[(uint32_t)q1 | (((uint32_t)qh_b << sh2) & 256U)];

        const int idx = (b << 8) + (lane << 3);
        const float4 xa = *(const float4 *)(x + idx);
        const float4 xb = *(const float4 *)(x + idx + 4);
        float v0 = (float)( g1        & 0xFFU); if (sgn & 0x01U) v0 = -v0;
        float v1 = (float)((g1 >>  8) & 0xFFU); if (sgn & 0x02U) v1 = -v1;
        float v2 = (float)((g1 >> 16) & 0xFFU); if (sgn & 0x04U) v2 = -v2;
        float v3 = (float)((g1 >> 24) & 0xFFU); if (sgn & 0x08U) v3 = -v3;
        float v4 = (float)( g2        & 0xFFU); if (sgn & 0x10U) v4 = -v4;
        float v5 = (float)((g2 >>  8) & 0xFFU); if (sgn & 0x20U) v5 = -v5;
        float v6 = (float)((g2 >> 16) & 0xFFU); if (sgn & 0x40U) v6 = -v6;
        float v7 = (float)((g2 >> 24) & 0xFFU); if (sgn & 0x80U) v7 = -v7;
        float s = fmaf(v0, xa.x, fmaf(v1, xa.y, fmaf(v2, xa.z, v3 * xa.w)))
                + fmaf(v4, xb.x, fmaf(v5, xb.y, fmaf(v6, xb.z, v7 * xb.w)));
        acc = fmaf(db, s, acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_iq4_nl(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const int nb = K >> 5; /* K / 32 */
    float acc = 0.0f;
    const int j = lane & 15;
    const int hi = lane >> 4; /* 0 = low nibble [0..15], 1 = high nibble [16..31] */
    const int lut = iq4nl_lut_init(lane);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 18;
        float d = load_f16_u8(blk);
        uint8_t q = blk[2 + j];
        int nib = hi ? (q >> 4) : (q & 0xF);
        acc = fmaf(d * iq4nl_shfl(lut, nib), x[(b << 5) + lane], acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_bf16(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const uint16_t *w = (const uint16_t *)row_ptr;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        uint32_t bits = ((uint32_t)w[k]) << 16;
        acc = fmaf(__uint_as_float(bits), x[k], acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_f16(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const __half *w = (const __half *)row_ptr;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__half2float(w[k]), x[k], acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_f32(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const float *w = (const float *)row_ptr;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(w[k], x[k], acc);
    }
    return warp_reduce_sum(acc);
}

/* Fused B=2 dot-product primitives: read quantized weights ONCE for two input vectors x0, x1 */
__device__ __forceinline__ void dot_row_q8_0_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                const float * __restrict__ x1, int K, int lane,
                                                float *out0, float *out1) {
    const int nb = K >> 5;
    const int sub_b = lane >> 3;
    const int j     = lane & 7;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int b = sub_b; b < nb; b += 4) {
        const uint8_t *blk = row_ptr + (size_t)b * 34;
        float d = load_f16_u8(blk);
        const uint16_t *q16 = (const uint16_t *)(blk + 2 + (j << 2));
        uint32_t q4 = (uint32_t)q16[0] | ((uint32_t)q16[1] << 16);
        int off = (b << 5) + (j << 2);
        float4 a = *(const float4 *)(x0 + off);
        float4 c = *(const float4 *)(x1 + off);

        float q0 = (float)(int8_t)(q4);
        float q1 = (float)(int8_t)(q4 >> 8);
        float q2 = (float)(int8_t)(q4 >> 16);
        float q3 = (float)(int8_t)(q4 >> 24);
        acc0 = fmaf(d, fmaf(q0, a.x, fmaf(q1, a.y, fmaf(q2, a.z, q3 * a.w))), acc0);
        acc1 = fmaf(d, fmaf(q0, c.x, fmaf(q1, c.y, fmaf(q2, c.z, q3 * c.w))), acc1);
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_q4_k_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                const float * __restrict__ x1, int K, int lane,
                                                float *out0, float *out1) {
    const int nb = K >> 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 144;
        float d    = load_f16_u8(blk + 0);
        float dmin = load_f16_u8(blk + 2);
        const uint8_t *scales = blk + 4;
        const uint8_t *qs     = blk + 16;
        const int base = b << 8;

        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            dev_get_scale_min_k4(g * 2 + 0, scales, &sc1, &m1);
            dev_get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            uint8_t q = qs[g * 32 + lane];
            float w1 = fmaf(d * (float)sc1, (float)(q & 0xF), -dmin * (float)m1);
            float w2 = fmaf(d * (float)sc2, (float)(q >>  4), -dmin * (float)m2);
            int idx = base + g * 64 + lane;
            acc0 = fmaf(w1, x0[idx], fmaf(w2, x0[idx + 32], acc0));
            acc1 = fmaf(w1, x1[idx], fmaf(w2, x1[idx + 32], acc1));
        }
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_q4_k_p3_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                   const float * __restrict__ x1, int K, int lane,
                                                   float *out0, float *out1) {
    const int nb = K >> 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 112;
        float d    = load_f16_u8(blk + 0);
        float dmin = load_f16_u8(blk + 2);
        const uint8_t *scales = blk + 4;
        uint8_t p2l = blk[16 + lane];
        uint8_t p2h = blk[48 + lane];
        uint8_t p1  = blk[80 + lane];
        const int base = b << 8;

        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            dev_get_scale_min_k4(g * 2 + 0, scales, &sc1, &m1);
            dev_get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            int q1 = (int)(((p2l >> (2 * g)) & 3U) << 2) | (int)(((p1 >> g)       & 1U) << 1);
            int q2 = (int)(((p2h >> (2 * g)) & 3U) << 2) | (int)(((p1 >> (4 + g)) & 1U) << 1);
            float w1 = fmaf(d * (float)sc1, (float)q1 + 0.5f, -dmin * (float)m1);
            float w2 = fmaf(d * (float)sc2, (float)q2 + 0.5f, -dmin * (float)m2);
            int idx = base + g * 64 + lane;
            acc0 = fmaf(w1, x0[idx], fmaf(w2, x0[idx + 32], acc0));
            acc1 = fmaf(w1, x1[idx], fmaf(w2, x1[idx + 32], acc1));
        }
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_q4_k_p2_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                   const float * __restrict__ x1, int K, int lane,
                                                   float *out0, float *out1) {
    const int nb = K >> 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 80;
        float d    = load_f16_u8(blk + 0);
        float dmin = load_f16_u8(blk + 2);
        const uint8_t *scales = blk + 4;
        uint8_t p2l = blk[16 + lane];
        uint8_t p2h = blk[48 + lane];
        const int base = b << 8;

        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            dev_get_scale_min_k4(g * 2 + 0, scales, &sc1, &m1);
            dev_get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            int q1 = (int)(((p2l >> (2 * g)) & 3U) << 2);
            int q2 = (int)(((p2h >> (2 * g)) & 3U) << 2);
            float w1 = fmaf(d * (float)sc1, (float)q1 + 1.5f, -dmin * (float)m1);
            float w2 = fmaf(d * (float)sc2, (float)q2 + 1.5f, -dmin * (float)m2);
            int idx = base + g * 64 + lane;
            acc0 = fmaf(w1, x0[idx], fmaf(w2, x0[idx + 32], acc0));
            acc1 = fmaf(w1, x1[idx], fmaf(w2, x1[idx + 32], acc1));
        }
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_iq4_xs_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                  const float * __restrict__ x1, int K, int lane,
                                                  float *out0, float *out1) {
    const int nb = K >> 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    const int j = lane & 15;
    const int sub = lane >> 4;
    const int lut = iq4nl_lut_init(lane);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 136;
        float d = load_f16_u8(blk + 0);
        uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        const uint8_t *scales_l = blk + 4;
        const uint8_t *qs       = blk + 8;
        const int base = b << 8;

        #pragma unroll
        for (int half = 0; half < 4; half++) {
            int ib = half * 2 + sub;
            int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) |
                     (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            uint8_t q = qs[ib * 16 + j];
            int idx = base + ib * 32 + j;
            float v0 = iq4nl_shfl(lut, q & 0xF);
            float v1 = iq4nl_shfl(lut, q >>  4);
            acc0 = fmaf(dl, v0 * x0[idx] + v1 * x0[idx + 16], acc0);
            acc1 = fmaf(dl, v0 * x1[idx] + v1 * x1[idx + 16], acc1);
        }
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_iq3_s_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                 const float * __restrict__ x1,
                                                 const uint32_t * __restrict__ grid, int K, int lane,
                                                 float *out0, float *out1) {
    const int nb = K >> 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const int sh1 = 8 - 2 * l;
    const int sh2 = 7 - 2 * l;

    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_ptr + (size_t)b * 110;
        float d = load_f16_u8(blk + 0);
        uint8_t sc_byte = blk[106 + (ib >> 1)];
        int sc_nib = (ib & 1) ? (sc_byte >> 4) : (sc_byte & 0xF);
        float db = d * (float)(1 + 2 * sc_nib);

        uint8_t qh_b = blk[66 + ib];
        uint8_t q0   = blk[2 + ib * 8 + 2 * l + 0];
        uint8_t q1   = blk[2 + ib * 8 + 2 * l + 1];
        uint8_t sgn  = blk[74 + ib * 4 + l];

        uint32_t g1 = grid[(uint32_t)q0 | (((uint32_t)qh_b << sh1) & 256U)];
        uint32_t g2 = grid[(uint32_t)q1 | (((uint32_t)qh_b << sh2) & 256U)];

        const int idx = (b << 8) + (lane << 3);
        const float4 a0 = *(const float4 *)(x0 + idx),     b0 = *(const float4 *)(x0 + idx + 4);
        const float4 a1 = *(const float4 *)(x1 + idx),     b1 = *(const float4 *)(x1 + idx + 4);
        float v0 = (float)( g1        & 0xFFU); if (sgn & 0x01U) v0 = -v0;
        float v1 = (float)((g1 >>  8) & 0xFFU); if (sgn & 0x02U) v1 = -v1;
        float v2 = (float)((g1 >> 16) & 0xFFU); if (sgn & 0x04U) v2 = -v2;
        float v3 = (float)((g1 >> 24) & 0xFFU); if (sgn & 0x08U) v3 = -v3;
        float v4 = (float)( g2        & 0xFFU); if (sgn & 0x10U) v4 = -v4;
        float v5 = (float)((g2 >>  8) & 0xFFU); if (sgn & 0x20U) v5 = -v5;
        float v6 = (float)((g2 >> 16) & 0xFFU); if (sgn & 0x40U) v6 = -v6;
        float v7 = (float)((g2 >> 24) & 0xFFU); if (sgn & 0x80U) v7 = -v7;
        float s0 = fmaf(v0, a0.x, fmaf(v1, a0.y, fmaf(v2, a0.z, v3 * a0.w)))
                 + fmaf(v4, b0.x, fmaf(v5, b0.y, fmaf(v6, b0.z, v7 * b0.w)));
        float s1 = fmaf(v0, a1.x, fmaf(v1, a1.y, fmaf(v2, a1.z, v3 * a1.w)))
                 + fmaf(v4, b1.x, fmaf(v5, b1.y, fmaf(v6, b1.z, v7 * b1.w)));
        acc0 = fmaf(db, s0, acc0);
        acc1 = fmaf(db, s1, acc1);
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_bf16_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                const float * __restrict__ x1, int K, int lane,
                                                float *out0, float *out1) {
    const uint16_t *w = (const uint16_t *)row_ptr;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float wf = __uint_as_float(((uint32_t)w[k]) << 16);
        acc0 = fmaf(wf, x0[k], acc0);
        acc1 = fmaf(wf, x1[k], acc1);
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_f32_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                               const float * __restrict__ x1, int K, int lane,
                                               float *out0, float *out1) {
    const float *w = (const float *)row_ptr;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float wf = w[k];
        acc0 = fmaf(wf, x0[k], acc0);
        acc1 = fmaf(wf, x1[k], acc1);
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

/* Zero-spill register-only TernaryNet decoders:
 * - Scalar decode_trit_lane (only for 1-row embedding dequant)
 * - Warp-coalesced 1-LDG.32 + __shfl_sync decoders (ZERO uncoalesced byte loads, ZERO c_pow3 serialization!) */
__device__ __forceinline__ uint32_t pow3_reg(int k) {
    uint32_t r = 1u;
    if (k & 1) r *= 3u;
    if (k & 2) r *= 9u;
    if (k & 4) r *= 81u;
    return r;
}

__device__ __forceinline__ int decode_trit_lane(const uint8_t *qs, const uint8_t *qh, int c, int lane) {
    uint32_t b, pw;
    if (lane < 20) {
        b  = qs[(c << 2) + (lane & 3)];
        pw = pow3_reg(lane >> 2);
    } else if (lane < 24) {
        b  = qs[16 + (c << 1)];
        pw = pow3_reg(lane - 20);
    } else if (lane < 28) {
        b  = qs[17 + (c << 1)];
        pw = pow3_reg(lane - 24);
    } else if (lane == 28) {
        b  = qs[16 + (c << 1)];
        pw = 81u;
    } else if (lane == 29) {
        b  = qs[17 + (c << 1)];
        pw = 81u;
    } else {
        b  = qh[c >> 1];
        pw = pow3_reg(((c & 1) << 1) + (lane - 30));
    }
    return (int)((((b * pw) & 0xFFu) * 3u) >> 8);
}

struct TritByteInfo {
    int      o0, o1, o2, o3; /* byte offsets in Part A (qs@+4, qh@+2) */
    int      deltaB;         /* +24 (lane<30) or +50 (lane>=30) -> Part B (qs@+28, qh@+52) */
    uint32_t pw_even, pw_odd;
};

__device__ __forceinline__ TritByteInfo trit_byte_init(int lane) {
    TritByteInfo t;
    if (lane < 20) {
        int b0 = 4 + (lane & 3);
        t.o0 = b0; t.o1 = b0 + 4; t.o2 = b0 + 8; t.o3 = b0 + 12;
        t.deltaB  = 24;
        t.pw_even = pow3_reg(lane >> 2);
        t.pw_odd  = t.pw_even;
    } else if (lane < 24) {
        t.o0 = 20; t.o1 = 22; t.o2 = 24; t.o3 = 26;
        t.deltaB  = 24;
        t.pw_even = pow3_reg(lane - 20);
        t.pw_odd  = t.pw_even;
    } else if (lane < 28) {
        t.o0 = 21; t.o1 = 23; t.o2 = 25; t.o3 = 27;
        t.deltaB  = 24;
        t.pw_even = pow3_reg(lane - 24);
        t.pw_odd  = t.pw_even;
    } else if (lane == 28) {
        t.o0 = 20; t.o1 = 22; t.o2 = 24; t.o3 = 26;
        t.deltaB  = 24;
        t.pw_even = 81u; t.pw_odd = 81u;
    } else if (lane == 29) {
        t.o0 = 21; t.o1 = 23; t.o2 = 25; t.o3 = 27;
        t.deltaB  = 24;
        t.pw_even = 81u; t.pw_odd = 81u;
    } else {
        t.o0 = 2;  t.o1 = 2;  t.o2 = 3;  t.o3 = 3;
        t.deltaB  = 50;
        t.pw_even = (lane == 30) ? 1u : 3u;
        t.pw_odd  = (lane == 30) ? 9u : 27u;
    }
    return t;
}

__device__ __forceinline__ int trit_u8(uint8_t b, uint32_t pw) {
    return (int)(((((uint32_t)b * pw) & 0xFFu) * 3u) >> 8);
}

__device__ __forceinline__ int p5_from_warp(uint32_t w, uint64_t h48, int c, int lane) {
    const int j   = lane & 3;
    const int grp = lane >> 2;
    uint32_t wa   = __shfl_sync(0xFFFFFFFFu, w, c << 1);
    uint32_t wb   = __shfl_sync(0xFFFFFFFFu, w, (c << 1) | 1);
    uint32_t a    = (wa >> (j << 3)) & 0xFFu;
    uint32_t b    = (wb >> (j << 3)) & 0xFFu;
    uint32_t h3   = (uint32_t)((h48 >> (12 * c + 3 * j)) & 7u);
    uint32_t f_hi = ((a & 1u) | ((b & 1u) << 1) | (h3 << 2)) << 3;
    uint32_t f    = (grp < 3) ? (a & 0xFEu) : ((grp < 6) ? (b & 0xFEu) : f_hi);
    int steps     = (grp < 3) ? grp : ((grp < 6) ? (grp - 3) : (grp - 6));
    if (steps >= 1) f = (5u * f) & 0xFFu;
    if (steps >= 2) f = (5u * f) & 0xFFu;
    return (int)((5u * f) >> 8) - 2;
}

__device__ __forceinline__ float dot_row_t3_2(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    __shared__ uint32_t s_blk[8][28];
    uint32_t *sw = s_blk[threadIdx.x >> 5];
    const uint8_t *sb = (const uint8_t *)sw;
    const int nb = K >> 9; /* K / 512 */
    const TritByteInfo ti = trit_byte_init(lane);
    const int add_t = (lane < 30) ? 8 : 2;
    const int s_str = (lane < 30) ? 24 : 2;
    const int t0 = ti.o0 + add_t, t1 = ti.o1 + add_t, t2 = ti.o2 + add_t, t3 = ti.o3 + add_t;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)b * 108);
        if (lane < 27) sw[lane] = blk32[lane];
        __syncwarp();
        uint32_t wk = sw[0];
        const int base_b = b << 9;
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float d = c_t3_2_grid[(wk >> (s << 3)) & 0xFFu];
            const int sd = s * s_str;
            const int base_s = base_b + (s << 7) + lane;
            float ss = fmaf((float)(trit_u8(sb[t0 + sd], ti.pw_even) - 1), x[base_s +  0], 0.0f);
            ss       = fmaf((float)(trit_u8(sb[t1 + sd], ti.pw_odd)  - 1), x[base_s + 32], ss);
            ss       = fmaf((float)(trit_u8(sb[t2 + sd], ti.pw_even) - 1), x[base_s + 64], ss);
            ss       = fmaf((float)(trit_u8(sb[t3 + sd], ti.pw_odd)  - 1), x[base_s + 96], ss);
            acc = fmaf(d, ss, acc);
        }
        __syncwarp();
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_p5_1(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    const int nb = K >> 7; /* K / 128 */
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)b * 40);
        uint32_t w  = (lane < 10) ? blk32[lane] : 0u;
        uint32_t w8 = __shfl_sync(0xFFFFFFFFu, w, 8);
        uint32_t w9 = __shfl_sync(0xFFFFFFFFu, w, 9);
        float d     = __half2float(__ushort_as_half((uint16_t)(w9 >> 16)));
        uint64_t h48 = (uint64_t)w8 | ((uint64_t)(w9 & 0xFFFFu) << 32);
        const int base = b << 7;
        float ss = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            float q = (float)p5_from_warp(w, h48, c, lane);
            ss = fmaf(q, x[base + (c << 5) + lane], ss);
        }
        acc = fmaf(d, ss, acc);
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_u27_1(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    __shared__ uint32_t s_blk[8][20];
    uint32_t *sw = s_blk[threadIdx.x >> 5];
    const uint8_t *sb = (const uint8_t *)sw;
    const int nb = K >> 7; /* K / 128 */
    const TritByteInfo ti = trit_byte_init(lane);
    const int oB0 = ti.o0 + ti.deltaB, oB1 = ti.o1 + ti.deltaB, oB2 = ti.o2 + ti.deltaB, oB3 = ti.o3 + ti.deltaB;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)b * 80);
        if (lane < 20) sw[lane] = blk32[lane];
        __syncwarp();
        float d = __half2float(__ushort_as_half((uint16_t)(sw[0] & 0xFFFFu)));
        const int base = (b << 7) + lane;
        float q0 = (float)(9 * trit_u8(sb[ti.o0], ti.pw_even) + 3 * trit_u8(sb[oB0], ti.pw_even) + trit_u8(sb[ti.o0 + 52], ti.pw_even) - 13);
        float q1 = (float)(9 * trit_u8(sb[ti.o1], ti.pw_odd)  + 3 * trit_u8(sb[oB1], ti.pw_odd)  + trit_u8(sb[ti.o1 + 52], ti.pw_odd)  - 13);
        float q2 = (float)(9 * trit_u8(sb[ti.o2], ti.pw_even) + 3 * trit_u8(sb[oB2], ti.pw_even) + trit_u8(sb[ti.o2 + 52], ti.pw_even) - 13);
        float q3 = (float)(9 * trit_u8(sb[ti.o3], ti.pw_odd)  + 3 * trit_u8(sb[oB3], ti.pw_odd)  + trit_u8(sb[ti.o3 + 52], ti.pw_odd)  - 13);
        float ss = fmaf(q0, x[base + 0], fmaf(q1, x[base + 32], fmaf(q2, x[base + 64], q3 * x[base + 96])));
        acc = fmaf(d, ss, acc);
        __syncwarp();
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ float dot_row_u81_1(const uint8_t *row_ptr, const float * __restrict__ x, int K, int lane) {
    __shared__ uint32_t s_blk[8][28];
    uint32_t *sw = s_blk[threadIdx.x >> 5];
    const uint8_t *sb = (const uint8_t *)sw;
    const int nb = K >> 7; /* K / 128 */
    const TritByteInfo ti = trit_byte_init(lane);
    const int oB0 = ti.o0 + ti.deltaB, oB1 = ti.o1 + ti.deltaB, oB2 = ti.o2 + ti.deltaB, oB3 = ti.o3 + ti.deltaB;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)b * 108);
        if (lane < 27) sw[lane] = blk32[lane];
        __syncwarp();
        float d = __half2float(__ushort_as_half((uint16_t)(sw[0] & 0xFFFFu)));
        const int base = (b << 7) + lane;
        float q0 = (float)(27 * trit_u8(sb[ti.o0], ti.pw_even) + 9 * trit_u8(sb[oB0], ti.pw_even) + 3 * trit_u8(sb[ti.o0 + 52], ti.pw_even) + trit_u8(sb[oB0 + 52], ti.pw_even) - 40);
        float q1 = (float)(27 * trit_u8(sb[ti.o1], ti.pw_odd)  + 9 * trit_u8(sb[oB1], ti.pw_odd)  + 3 * trit_u8(sb[ti.o1 + 52], ti.pw_odd)  + trit_u8(sb[oB1 + 52], ti.pw_odd)  - 40);
        float q2 = (float)(27 * trit_u8(sb[ti.o2], ti.pw_even) + 9 * trit_u8(sb[oB2], ti.pw_even) + 3 * trit_u8(sb[ti.o2 + 52], ti.pw_even) + trit_u8(sb[oB2 + 52], ti.pw_even) - 40);
        float q3 = (float)(27 * trit_u8(sb[ti.o3], ti.pw_odd)  + 9 * trit_u8(sb[oB3], ti.pw_odd)  + 3 * trit_u8(sb[ti.o3 + 52], ti.pw_odd)  + trit_u8(sb[oB3 + 52], ti.pw_odd)  - 40);
        float ss = fmaf(q0, x[base + 0], fmaf(q1, x[base + 32], fmaf(q2, x[base + 64], q3 * x[base + 96])));
        acc = fmaf(d, ss, acc);
        __syncwarp();
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ void dot_row_f16_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                               const float * __restrict__ x1, int K, int lane,
                                               float *out0, float *out1) {
    const __half *w = (const __half *)row_ptr;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float wf = __half2float(w[k]);
        acc0 = fmaf(wf, x0[k], acc0);
        acc1 = fmaf(wf, x1[k], acc1);
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_t3_2_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                const float * __restrict__ x1, int K, int lane,
                                                float *out0, float *out1) {
    __shared__ uint32_t s_blk[8][28];
    uint32_t *sw = s_blk[threadIdx.x >> 5];
    const uint8_t *sb = (const uint8_t *)sw;
    const int nb = K >> 9;
    const TritByteInfo ti = trit_byte_init(lane);
    const int add_t = (lane < 30) ? 8 : 2;
    const int s_str = (lane < 30) ? 24 : 2;
    const int t0 = ti.o0 + add_t, t1 = ti.o1 + add_t, t2 = ti.o2 + add_t, t3 = ti.o3 + add_t;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)b * 108);
        if (lane < 27) sw[lane] = blk32[lane];
        __syncwarp();
        uint32_t wk = sw[0];
        const int base_b = b << 9;
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            float d = c_t3_2_grid[(wk >> (s << 3)) & 0xFFu];
            const int sd = s * s_str;
            const int base_s = base_b + (s << 7) + lane;
            float q0 = (float)(trit_u8(sb[t0 + sd], ti.pw_even) - 1);
            float q1 = (float)(trit_u8(sb[t1 + sd], ti.pw_odd)  - 1);
            float q2 = (float)(trit_u8(sb[t2 + sd], ti.pw_even) - 1);
            float q3 = (float)(trit_u8(sb[t3 + sd], ti.pw_odd)  - 1);
            float s0 = fmaf(q0, x0[base_s + 0], fmaf(q1, x0[base_s + 32], fmaf(q2, x0[base_s + 64], q3 * x0[base_s + 96])));
            float s1 = fmaf(q0, x1[base_s + 0], fmaf(q1, x1[base_s + 32], fmaf(q2, x1[base_s + 64], q3 * x1[base_s + 96])));
            acc0 = fmaf(d, s0, acc0);
            acc1 = fmaf(d, s1, acc1);
        }
        __syncwarp();
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_p5_1_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                const float * __restrict__ x1, int K, int lane,
                                                float *out0, float *out1) {
    const int nb = K >> 7;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)b * 40);
        uint32_t w  = (lane < 10) ? blk32[lane] : 0u;
        uint32_t w8 = __shfl_sync(0xFFFFFFFFu, w, 8);
        uint32_t w9 = __shfl_sync(0xFFFFFFFFu, w, 9);
        float d     = __half2float(__ushort_as_half((uint16_t)(w9 >> 16)));
        uint64_t h48 = (uint64_t)w8 | ((uint64_t)(w9 & 0xFFFFu) << 32);
        const int base = b << 7;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            float q = (float)p5_from_warp(w, h48, c, lane);
            int idx = base + (c << 5) + lane;
            s0 = fmaf(q, x0[idx], s0);
            s1 = fmaf(q, x1[idx], s1);
        }
        acc0 = fmaf(d, s0, acc0);
        acc1 = fmaf(d, s1, acc1);
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_u27_1_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                 const float * __restrict__ x1, int K, int lane,
                                                 float *out0, float *out1) {
    __shared__ uint32_t s_blk[8][20];
    uint32_t *sw = s_blk[threadIdx.x >> 5];
    const uint8_t *sb = (const uint8_t *)sw;
    const int nb = K >> 7;
    const TritByteInfo ti = trit_byte_init(lane);
    const int oB0 = ti.o0 + ti.deltaB, oB1 = ti.o1 + ti.deltaB, oB2 = ti.o2 + ti.deltaB, oB3 = ti.o3 + ti.deltaB;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)b * 80);
        if (lane < 20) sw[lane] = blk32[lane];
        __syncwarp();
        float d = __half2float(__ushort_as_half((uint16_t)(sw[0] & 0xFFFFu)));
        const int base = (b << 7) + lane;
        float q0 = (float)(9 * trit_u8(sb[ti.o0], ti.pw_even) + 3 * trit_u8(sb[oB0], ti.pw_even) + trit_u8(sb[ti.o0 + 52], ti.pw_even) - 13);
        float q1 = (float)(9 * trit_u8(sb[ti.o1], ti.pw_odd)  + 3 * trit_u8(sb[oB1], ti.pw_odd)  + trit_u8(sb[ti.o1 + 52], ti.pw_odd)  - 13);
        float q2 = (float)(9 * trit_u8(sb[ti.o2], ti.pw_even) + 3 * trit_u8(sb[oB2], ti.pw_even) + trit_u8(sb[ti.o2 + 52], ti.pw_even) - 13);
        float q3 = (float)(9 * trit_u8(sb[ti.o3], ti.pw_odd)  + 3 * trit_u8(sb[oB3], ti.pw_odd)  + trit_u8(sb[ti.o3 + 52], ti.pw_odd)  - 13);
        float s0 = fmaf(q0, x0[base + 0], fmaf(q1, x0[base + 32], fmaf(q2, x0[base + 64], q3 * x0[base + 96])));
        float s1 = fmaf(q0, x1[base + 0], fmaf(q1, x1[base + 32], fmaf(q2, x1[base + 64], q3 * x1[base + 96])));
        acc0 = fmaf(d, s0, acc0);
        acc1 = fmaf(d, s1, acc1);
        __syncwarp();
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_row_u81_1_b2(const uint8_t *row_ptr, const float * __restrict__ x0,
                                                 const float * __restrict__ x1, int K, int lane,
                                                 float *out0, float *out1) {
    __shared__ uint32_t s_blk[8][28];
    uint32_t *sw = s_blk[threadIdx.x >> 5];
    const uint8_t *sb = (const uint8_t *)sw;
    const int nb = K >> 7;
    const TritByteInfo ti = trit_byte_init(lane);
    const int oB0 = ti.o0 + ti.deltaB, oB1 = ti.o1 + ti.deltaB, oB2 = ti.o2 + ti.deltaB, oB3 = ti.o3 + ti.deltaB;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)b * 108);
        if (lane < 27) sw[lane] = blk32[lane];
        __syncwarp();
        float d = __half2float(__ushort_as_half((uint16_t)(sw[0] & 0xFFFFu)));
        const int base = (b << 7) + lane;
        float q0 = (float)(27 * trit_u8(sb[ti.o0], ti.pw_even) + 9 * trit_u8(sb[oB0], ti.pw_even) + 3 * trit_u8(sb[ti.o0 + 52], ti.pw_even) + trit_u8(sb[oB0 + 52], ti.pw_even) - 40);
        float q1 = (float)(27 * trit_u8(sb[ti.o1], ti.pw_odd)  + 9 * trit_u8(sb[oB1], ti.pw_odd)  + 3 * trit_u8(sb[ti.o1 + 52], ti.pw_odd)  + trit_u8(sb[oB1 + 52], ti.pw_odd)  - 40);
        float q2 = (float)(27 * trit_u8(sb[ti.o2], ti.pw_even) + 9 * trit_u8(sb[oB2], ti.pw_even) + 3 * trit_u8(sb[ti.o2 + 52], ti.pw_even) + trit_u8(sb[oB2 + 52], ti.pw_even) - 40);
        float q3 = (float)(27 * trit_u8(sb[ti.o3], ti.pw_odd)  + 9 * trit_u8(sb[oB3], ti.pw_odd)  + 3 * trit_u8(sb[ti.o3 + 52], ti.pw_odd)  + trit_u8(sb[oB3 + 52], ti.pw_odd)  - 40);
        float s0 = fmaf(q0, x0[base + 0], fmaf(q1, x0[base + 32], fmaf(q2, x0[base + 64], q3 * x0[base + 96])));
        float s1 = fmaf(q0, x1[base + 0], fmaf(q1, x1[base + 32], fmaf(q2, x1[base + 64], q3 * x1[base + 96])));
        acc0 = fmaf(d, s0, acc0);
        acc1 = fmaf(d, s1, acc1);
        __syncwarp();
    }
    *out0 = warp_reduce_sum(acc0);
    *out1 = warp_reduce_sum(acc1);
}

/* ============================================================================
 * 1. Embedding & PLE Dequantization + HC Init + Sylvester Walsh-Hadamard
 * ============================================================================ */

__global__ void dequant_u27_1_row_kernel(const uint8_t * __restrict__ row_ptr,
                                         float * __restrict__ out, int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    int b    = idx >> 7;
    int in_b = idx & 127;
    int c    = in_b >> 5;
    int lane = in_b & 31;
    const uint8_t *blk = row_ptr + (size_t)b * 80;
    float d = load_f16_u8(blk);
    int ta = decode_trit_lane(blk + 4,  blk + 2,  c, lane);
    int tb = decode_trit_lane(blk + 28, blk + 52, c, lane);
    int tc = decode_trit_lane(blk + 56, blk + 54, c, lane);
    out[idx] = d * (float)(9 * ta + 3 * tb + tc - 13);
}

__global__ void dequant_u27_1_batch_kernel(const uint8_t * __restrict__ table,
                                           const int32_t * __restrict__ tok_ids,
                                           float * __restrict__ out_batch,
                                           int n_elems, size_t row_bytes) {
    int t   = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    int b    = idx >> 7;
    int in_b = idx & 127;
    int c    = in_b >> 5;
    int lane = in_b & 31;
    const uint8_t *blk = table + (size_t)tok_ids[t] * row_bytes + (size_t)b * 80;
    float d = load_f16_u8(blk);
    int ta = decode_trit_lane(blk + 4,  blk + 2,  c, lane);
    int tb = decode_trit_lane(blk + 28, blk + 52, c, lane);
    int tc = decode_trit_lane(blk + 56, blk + 54, c, lane);
    out_batch[(size_t)t * n_elems + idx] = d * (float)(9 * ta + 3 * tb + tc - 13);
}

/* Normalized Sylvester Walsh-Hadamard Transform with explicit +/-1 signs (B=256, 512, or 1024) */
__global__ void hadamard_strided_kernel(const float *in, float *out,
                                        const float * __restrict__ signs,
                                        int stride, int block_size) {
    __shared__ float sm[1024];
    const int blk_id = blockIdx.x;
    const int tok_id = blockIdx.y;
    const int tid    = threadIdx.x; /* 0 .. block_size/2 - 1 */
    const int half   = block_size >> 1;
    const int col0   = blk_id * block_size;
    const size_t base = (size_t)tok_id * stride + col0;

    float s0 = signs ? signs[col0 + tid]        : 1.0f;
    float s1 = signs ? signs[col0 + tid + half] : 1.0f;
    sm[tid]        = in[base + tid]        * s0;
    sm[tid + half] = in[base + tid + half] * s1;
    __syncthreads();

    for (int st = 1; st < block_size; st <<= 1) {
        int i0 = (tid / st) * (st << 1) + (tid % st);
        int i1 = i0 + st;
        float a = sm[i0], b = sm[i1];
        sm[i0] = a + b;
        sm[i1] = a - b;
        __syncthreads();
    }

    float inv_sqrt = rsqrtf((float)block_size);
    out[base + tid]        = sm[tid]        * inv_sqrt;
    out[base + tid + half] = sm[tid + half] * inv_sqrt;
}

extern "C" void q4_cuda_hadamard_strided(const float *d_in, float *d_out, const float *d_signs,
                                         int dim, int stride, int block_size, int B, cudaStream_t stream) {
    if (B <= 0 || dim <= 0 || block_size <= 0 || block_size > 1024) return;
    dim3 grid(dim / block_size, B);
    hadamard_strided_kernel<<<grid, block_size / 2, 0, stream>>>(d_in, d_out, d_signs, stride, block_size);
}

__global__ void dequant_iq4_nl_kernel(const uint8_t * __restrict__ raw, float * __restrict__ out, int n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    int b  = idx >> 5;
    int el = idx & 31;
    const uint8_t *blk = raw + (size_t)b * 18;
    float d = load_f16_u8(blk);
    uint8_t q = blk[2 + (el & 15)];
    int nib = (el < 16) ? (q & 0xF) : (q >> 4);
    out[idx] = d * (float)c_kvalues_iq4nl[nib];
}

extern "C" void q4_cuda_dequant_iq4_nl_row(const void *d_table, int row_idx, float *d_out,
                                           int n_elems, cudaStream_t stream) {
    size_t row_bytes = (size_t)(n_elems / 32) * 18;
    const uint8_t *row_ptr = (const uint8_t *)d_table + (size_t)row_idx * row_bytes;
    int threads = 256;
    int blocks = (n_elems + threads - 1) / threads;
    dequant_iq4_nl_kernel<<<blocks, threads, 0, stream>>>(row_ptr, d_out, n_elems);
}

extern "C" void q4_cuda_dequant_embd_row(const void *d_table, uint16_t w_type, int row_idx, float *d_out,
                                         int n_elems, cudaStream_t stream) {
    if (w_type == Q4_TYPE_U27_1) {
        size_t row_bytes = (size_t)(n_elems / 128) * 80;
        const uint8_t *row_ptr = (const uint8_t *)d_table + (size_t)row_idx * row_bytes;
        int threads = 256;
        int blocks = (n_elems + threads - 1) / threads;
        dequant_u27_1_row_kernel<<<blocks, threads, 0, stream>>>(row_ptr, d_out, n_elems);
    } else {
        q4_cuda_dequant_iq4_nl_row(d_table, row_idx, d_out, n_elems, stream);
    }
}

extern "C" void q4_cuda_dequant_iq4_nl_buf(const void *d_raw, float *d_out,
                                           int n_elems, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n_elems + threads - 1) / threads;
    dequant_iq4_nl_kernel<<<blocks, threads, 0, stream>>>((const uint8_t *)d_raw, d_out, n_elems);
}

__global__ void hc_init_kernel(const float * __restrict__ embd, float * __restrict__ res_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Q4_D_MODEL) {
        float v = embd[i];
        res_hc[0 * Q4_D_MODEL + i] = v;
        res_hc[1 * Q4_D_MODEL + i] = v;
        res_hc[2 * Q4_D_MODEL + i] = v;
        res_hc[3 * Q4_D_MODEL + i] = v;
    }
}

extern "C" void q4_cuda_hc_init(const float *d_embd, float *d_res_hc, cudaStream_t stream) {
    hc_init_kernel<<<Q4_D_MODEL / 256, 256, 0, stream>>>(d_embd, d_res_hc);
}

/* ============================================================================
 * 2. Universal On-the-Fly Dequantizing GEMV (4 warps/block = 128 threads/block)
 * ============================================================================ */

template <int WTYPE>
__global__ void gemv_warp_kernel(const uint8_t * __restrict__ W,
                                 const float * __restrict__ x,
                                 float * __restrict__ y,
                                 int M, int K, size_t row_bytes, float scale) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= M) return;

    const uint8_t *rp = W + (size_t)row * row_bytes;
    float sum = 0.0f;
    if      constexpr (WTYPE == Q4_TYPE_Q8_0)   sum = dot_row_q8_0(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_Q4_K)   sum = dot_row_q4_k(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_Q6_K)   sum = dot_row_q6_k(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_IQ4_XS) sum = dot_row_iq4_xs(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_IQ3_S)  sum = dot_row_iq3_s(rp, x, g_iq3s_grid, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_IQ4_NL) sum = dot_row_iq4_nl(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_BF16)   sum = dot_row_bf16(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_F16)    sum = dot_row_f16(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_F32)    sum = dot_row_f32(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_T3_2)   sum = dot_row_t3_2(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_P5_1)   sum = dot_row_p5_1(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_U27_1)  sum = dot_row_u27_1(rp, x, K, lane);
    else if constexpr (WTYPE == Q4_TYPE_U81_1)  sum = dot_row_u81_1(rp, x, K, lane);

    if (lane == 0) y[row] = sum * scale;
}

/* Split LM Head kernels (output_hi U81_1 + output_lo U27_1) scattering directly via output_fwd_perm
 * 2 rows/warp = 16 rows/CTA + float4 s_x load (matching gemv_q6k_multiwarp_kernel) */
template <int WTYPE>
__global__ void split_lm_head_b1_kernel(const uint8_t * __restrict__ W,
                                        const int32_t * __restrict__ fwd_perm,
                                        const float * __restrict__ x,
                                        float * __restrict__ y,
                                        int M, int K, size_t row_bytes) {
    __shared__ float s_x[Q4_D_MODEL];
    const int tid = threadIdx.x;
    const float4 *x4 = (const float4 *)x;
    float4 *sx4      = (float4 *)s_x;
    sx4[tid]       = x4[tid];
    sx4[tid + 256] = x4[tid + 256];
    __syncthreads();

    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int base_row = blockIdx.x * 16 + warp_id * 2;
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = base_row + r;
        if (row >= M) break;
        const uint8_t *rp = W + (size_t)row * row_bytes;
        float s = 0.0f;
        if      constexpr (WTYPE == Q4_TYPE_U81_1) s = dot_row_u81_1(rp, s_x, K, lane);
        else if constexpr (WTYPE == Q4_TYPE_U27_1) s = dot_row_u27_1(rp, s_x, K, lane);
        if (lane == 0) y[fwd_perm[row]] = s;
    }
}

template <int WTYPE>
__global__ void split_lm_head_b2_kernel(const uint8_t * __restrict__ W,
                                        const int32_t * __restrict__ fwd_perm,
                                        const float * __restrict__ x0,
                                        const float * __restrict__ x1,
                                        float * __restrict__ y0,
                                        float * __restrict__ y1,
                                        int M, int K, size_t row_bytes) {
    __shared__ float s_x0[Q4_D_MODEL];
    __shared__ float s_x1[Q4_D_MODEL];
    const int tid = threadIdx.x;
    const float4 *x0_4 = (const float4 *)x0;
    const float4 *x1_4 = (const float4 *)x1;
    float4 *sx0_4 = (float4 *)s_x0, *sx1_4 = (float4 *)s_x1;
    sx0_4[tid] = x0_4[tid]; sx0_4[tid + 256] = x0_4[tid + 256];
    sx1_4[tid] = x1_4[tid]; sx1_4[tid + 256] = x1_4[tid + 256];
    __syncthreads();

    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int base_row = blockIdx.x * 16 + warp_id * 2;
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = base_row + r;
        if (row >= M) break;
        const uint8_t *rp = W + (size_t)row * row_bytes;
        float s0 = 0.0f, s1 = 0.0f;
        if      constexpr (WTYPE == Q4_TYPE_U81_1) dot_row_u81_1_b2(rp, s_x0, s_x1, K, lane, &s0, &s1);
        else if constexpr (WTYPE == Q4_TYPE_U27_1) dot_row_u27_1_b2(rp, s_x0, s_x1, K, lane, &s0, &s1);
        if (lane == 0) {
            int dst = fwd_perm[row];
            y0[dst] = s0;
            y1[dst] = s1;
        }
    }
}

template <int WTYPE>
__global__ void split_lm_head_b3_kernel(const uint8_t * __restrict__ W,
                                        const int32_t * __restrict__ fwd_perm,
                                        const float * __restrict__ x0,
                                        const float * __restrict__ x1,
                                        const float * __restrict__ x2,
                                        float * __restrict__ y0,
                                        float * __restrict__ y1,
                                        float * __restrict__ y2,
                                        int M, int K, size_t row_bytes) {
    __shared__ float s_x0[Q4_D_MODEL];
    __shared__ float s_x1[Q4_D_MODEL];
    __shared__ float s_x2[Q4_D_MODEL];
    __shared__ uint32_t s_blk[8][28];
    const int tid = threadIdx.x;
    const float4 *x0_4 = (const float4 *)x0, *x1_4 = (const float4 *)x1, *x2_4 = (const float4 *)x2;
    float4 *sx0_4 = (float4 *)s_x0, *sx1_4 = (float4 *)s_x1, *sx2_4 = (float4 *)s_x2;
    sx0_4[tid] = x0_4[tid]; sx0_4[tid + 256] = x0_4[tid + 256];
    sx1_4[tid] = x1_4[tid]; sx1_4[tid + 256] = x1_4[tid + 256];
    sx2_4[tid] = x2_4[tid]; sx2_4[tid + 256] = x2_4[tid + 256];
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    uint32_t *sw = s_blk[warp_id];
    const uint8_t *sb = (const uint8_t *)sw;
    const int nb = K >> 7;
    const TritByteInfo ti = trit_byte_init(lane);
    const int oB0 = ti.o0 + ti.deltaB, oB1 = ti.o1 + ti.deltaB, oB2 = ti.o2 + ti.deltaB, oB3 = ti.o3 + ti.deltaB;
    const int base_row = blockIdx.x * 16 + warp_id * 2;
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = base_row + r;
        if (row >= M) break;
        const uint8_t *rp = W + (size_t)row * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint32_t *blk32 = (const uint32_t *)(rp + (size_t)b * (WTYPE == Q4_TYPE_U81_1 ? 108 : 80));
            if (lane < (WTYPE == Q4_TYPE_U81_1 ? 27 : 20)) sw[lane] = blk32[lane];
            __syncwarp();
            float d = __half2float(__ushort_as_half((uint16_t)(sw[0] & 0xFFFFu)));
            const int base = (b << 7) + lane;
            float q0, q1, q2, q3;
            if constexpr (WTYPE == Q4_TYPE_U81_1) {
                q0 = (float)(27 * trit_u8(sb[ti.o0], ti.pw_even) + 9 * trit_u8(sb[oB0], ti.pw_even) + 3 * trit_u8(sb[ti.o0 + 52], ti.pw_even) + trit_u8(sb[oB0 + 52], ti.pw_even) - 40);
                q1 = (float)(27 * trit_u8(sb[ti.o1], ti.pw_odd)  + 9 * trit_u8(sb[oB1], ti.pw_odd)  + 3 * trit_u8(sb[ti.o1 + 52], ti.pw_odd)  + trit_u8(sb[oB1 + 52], ti.pw_odd)  - 40);
                q2 = (float)(27 * trit_u8(sb[ti.o2], ti.pw_even) + 9 * trit_u8(sb[oB2], ti.pw_even) + 3 * trit_u8(sb[ti.o2 + 52], ti.pw_even) + trit_u8(sb[oB2 + 52], ti.pw_even) - 40);
                q3 = (float)(27 * trit_u8(sb[ti.o3], ti.pw_odd)  + 9 * trit_u8(sb[oB3], ti.pw_odd)  + 3 * trit_u8(sb[ti.o3 + 52], ti.pw_odd)  + trit_u8(sb[oB3 + 52], ti.pw_odd)  - 40);
            } else {
                q0 = (float)(9 * trit_u8(sb[ti.o0], ti.pw_even) + 3 * trit_u8(sb[oB0], ti.pw_even) + trit_u8(sb[ti.o0 + 52], ti.pw_even) - 13);
                q1 = (float)(9 * trit_u8(sb[ti.o1], ti.pw_odd)  + 3 * trit_u8(sb[oB1], ti.pw_odd)  + trit_u8(sb[ti.o1 + 52], ti.pw_odd)  - 13);
                q2 = (float)(9 * trit_u8(sb[ti.o2], ti.pw_even) + 3 * trit_u8(sb[oB2], ti.pw_even) + trit_u8(sb[ti.o2 + 52], ti.pw_even) - 13);
                q3 = (float)(9 * trit_u8(sb[ti.o3], ti.pw_odd)  + 3 * trit_u8(sb[oB3], ti.pw_odd)  + trit_u8(sb[ti.o3 + 52], ti.pw_odd)  - 13);
            }
            float s0 = fmaf(q0, s_x0[base + 0], fmaf(q1, s_x0[base + 32], fmaf(q2, s_x0[base + 64], q3 * s_x0[base + 96])));
            float s1 = fmaf(q0, s_x1[base + 0], fmaf(q1, s_x1[base + 32], fmaf(q2, s_x1[base + 64], q3 * s_x1[base + 96])));
            float s2 = fmaf(q0, s_x2[base + 0], fmaf(q1, s_x2[base + 32], fmaf(q2, s_x2[base + 64], q3 * s_x2[base + 96])));
            acc0 = fmaf(d, s0, acc0);
            acc1 = fmaf(d, s1, acc1);
            acc2 = fmaf(d, s2, acc2);
            __syncwarp();
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        if (lane == 0) {
            int dst = fwd_perm[row];
            y0[dst] = acc0;
            y1[dst] = acc1;
            y2[dst] = acc2;
        }
    }
}

extern "C" void q4_cuda_split_lm_head_b1(const void *d_W_hi, int n_hi, const void *d_W_lo, int n_lo,
                                         const int32_t *d_fwd_perm, const float *d_x, float *d_y,
                                         int K, cudaStream_t stream) {
    size_t rb_hi = (size_t)(K / 128) * 108;
    size_t rb_lo = (size_t)(K / 128) * 80;
    split_lm_head_b1_kernel<Q4_TYPE_U81_1><<<(n_hi + 15) / 16, 256, 0, stream>>>(
        (const uint8_t *)d_W_hi, d_fwd_perm, d_x, d_y, n_hi, K, rb_hi);
    split_lm_head_b1_kernel<Q4_TYPE_U27_1><<<(n_lo + 15) / 16, 256, 0, stream>>>(
        (const uint8_t *)d_W_lo, d_fwd_perm + n_hi, d_x, d_y, n_lo, K, rb_lo);
}

extern "C" void q4_cuda_split_lm_head_b2(const void *d_W_hi, int n_hi, const void *d_W_lo, int n_lo,
                                         const int32_t *d_fwd_perm, const float *d_x0, const float *d_x1,
                                         float *d_y0, float *d_y1, int K, cudaStream_t stream) {
    size_t rb_hi = (size_t)(K / 128) * 108;
    size_t rb_lo = (size_t)(K / 128) * 80;
    split_lm_head_b2_kernel<Q4_TYPE_U81_1><<<(n_hi + 15) / 16, 256, 0, stream>>>(
        (const uint8_t *)d_W_hi, d_fwd_perm, d_x0, d_x1, d_y0, d_y1, n_hi, K, rb_hi);
    split_lm_head_b2_kernel<Q4_TYPE_U27_1><<<(n_lo + 15) / 16, 256, 0, stream>>>(
        (const uint8_t *)d_W_lo, d_fwd_perm + n_hi, d_x0, d_x1, d_y0, d_y1, n_lo, K, rb_lo);
}

extern "C" void q4_cuda_split_lm_head_b3(const void *d_W_hi, int n_hi, const void *d_W_lo, int n_lo,
                                         const int32_t *d_fwd_perm, const float *d_x0, const float *d_x1,
                                         const float *d_x2, float *d_y0, float *d_y1, float *d_y2,
                                         int K, cudaStream_t stream) {
    size_t rb_hi = (size_t)(K / 128) * 108;
    size_t rb_lo = (size_t)(K / 128) * 80;
    split_lm_head_b3_kernel<Q4_TYPE_U81_1><<<(n_hi + 15) / 16, 256, 0, stream>>>(
        (const uint8_t *)d_W_hi, d_fwd_perm, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, n_hi, K, rb_hi);
    split_lm_head_b3_kernel<Q4_TYPE_U27_1><<<(n_lo + 15) / 16, 256, 0, stream>>>(
        (const uint8_t *)d_W_lo, d_fwd_perm + n_hi, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, n_lo, K, rb_lo);
}

/* Optimized 1-pass uint16_t-packed Multi-Warp Q6_K GEMV for LM Head (output.weight [248320, 2048]):
 * Each lane handles 2 adjacent elements (uint16_t loads, float2 LDS.64) across h = lane>>4,
 * halving load instructions and scale casts and eliminating the inner half-loop! */
__global__ void gemv_q6k_multiwarp_kernel(const uint8_t * __restrict__ W,
                                          const float * __restrict__ x,
                                          float * __restrict__ y,
                                          int M, int K, size_t row_bytes, float scale) {
    __shared__ float s_x[Q4_D_MODEL];

    const int tid = threadIdx.x; /* 0..255 */
    const float4 *x4 = (const float4 *)x;
    float4 *sx4      = (float4 *)s_x;
    sx4[tid]       = x4[tid];
    sx4[tid + 256] = x4[tid + 256];
    __syncthreads();

    const int warp_id  = tid >> 5; /* 0..7 */
    const int lane     = tid & 31;
    const int h        = lane >> 4;   /* 0 or 1 */
    const int p        = lane & 15;   /* 0..15 -> covers l = 2*p and 2*p+1 */
    const int is       = p >> 3;      /* 0 or 1 (shared by both 2*p and 2*p+1!) */
    const int base_row = blockIdx.x * 16 + warp_id * 2;
    const int nb       = K >> 8;

    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = base_row + r;
        if (row >= M) break;
        const uint8_t *rp = W + (size_t)row * row_bytes;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (size_t)b * 210;
            float d = load_f16_u8(blk + 208);
            const uint16_t ql0w = *(const uint16_t *)(blk + h * 64 + 2 * p);
            const uint16_t ql1w = *(const uint16_t *)(blk + h * 64 + 32 + 2 * p);
            const uint16_t qhvw = *(const uint16_t *)(blk + 128 + h * 32 + 2 * p);
            const int8_t  *sc   = (const int8_t *)(blk + 192 + h * 8);
            const float sc0 = (float)sc[is + 0], sc2 = (float)sc[is + 2];
            const float sc4 = (float)sc[is + 4], sc6 = (float)sc[is + 6];

            int idx = (b << 8) + h * 128 + 2 * p;
            float2 x0 = *(const float2 *)(s_x + idx +  0);
            float2 x1 = *(const float2 *)(s_x + idx + 32);
            float2 x2 = *(const float2 *)(s_x + idx + 64);
            float2 x3 = *(const float2 *)(s_x + idx + 96);

            uint32_t ql0a = ql0w & 0xFFU, ql0b = ql0w >> 8;
            uint32_t ql1a = ql1w & 0xFFU, ql1b = ql1w >> 8;
            uint32_t qha  = qhvw & 0xFFU, qhb  = qhvw >> 8;

            float s = sc0 * ((float)((int)((ql0a & 0xFU) | (((qha >> 0) & 3U) << 4)) - 32) * x0.x
                           + (float)((int)((ql0b & 0xFU) | (((qhb >> 0) & 3U) << 4)) - 32) * x0.y)
                    + sc2 * ((float)((int)((ql1a & 0xFU) | (((qha >> 2) & 3U) << 4)) - 32) * x1.x
                           + (float)((int)((ql1b & 0xFU) | (((qhb >> 2) & 3U) << 4)) - 32) * x1.y)
                    + sc4 * ((float)((int)((ql0a >>  4)  | (((qha >> 4) & 3U) << 4)) - 32) * x2.x
                           + (float)((int)((ql0b >>  4)  | (((qhb >> 4) & 3U) << 4)) - 32) * x2.y)
                    + sc6 * ((float)((int)((ql1a >>  4)  | (((qha >> 6) & 3U) << 4)) - 32) * x3.x
                           + (float)((int)((ql1b >>  4)  | (((qhb >> 6) & 3U) << 4)) - 32) * x3.y);
            acc = fmaf(d, s, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) y[row] = acc * scale;
    }
}

/* Fused B=2 Multi-Warp 1-pass uint16_t-packed Q6_K GEMV */
__global__ void gemv_q6k_b2_kernel(const uint8_t * __restrict__ W,
                                   const float * __restrict__ x0,
                                   const float * __restrict__ x1,
                                   float * __restrict__ y0,
                                   float * __restrict__ y1,
                                   int M, int K, size_t row_bytes, float scale) {
    __shared__ float s_x0[Q4_D_MODEL];
    __shared__ float s_x1[Q4_D_MODEL];

    const int tid = threadIdx.x;
    const float4 *x0_4 = (const float4 *)x0;
    const float4 *x1_4 = (const float4 *)x1;
    float4 *sx0_4      = (float4 *)s_x0;
    float4 *sx1_4      = (float4 *)s_x1;
    sx0_4[tid]       = x0_4[tid];
    sx0_4[tid + 256] = x0_4[tid + 256];
    sx1_4[tid]       = x1_4[tid];
    sx1_4[tid + 256] = x1_4[tid + 256];
    __syncthreads();

    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int h        = lane >> 4;
    const int p        = lane & 15;
    const int is       = p >> 3;
    const int base_row = blockIdx.x * 16 + warp_id * 2;
    const int nb       = K >> 8;

    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = base_row + r;
        if (row >= M) break;
        const uint8_t *rp = W + (size_t)row * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (size_t)b * 210;
            float d = load_f16_u8(blk + 208);
            const uint16_t ql0w = *(const uint16_t *)(blk + h * 64 + 2 * p);
            const uint16_t ql1w = *(const uint16_t *)(blk + h * 64 + 32 + 2 * p);
            const uint16_t qhvw = *(const uint16_t *)(blk + 128 + h * 32 + 2 * p);
            const int8_t  *sc   = (const int8_t *)(blk + 192 + h * 8);
            const float sc0 = (float)sc[is + 0], sc2 = (float)sc[is + 2];
            const float sc4 = (float)sc[is + 4], sc6 = (float)sc[is + 6];

            uint32_t ql0a = ql0w & 0xFFU, ql0b = ql0w >> 8;
            uint32_t ql1a = ql1w & 0xFFU, ql1b = ql1w >> 8;
            uint32_t qha  = qhvw & 0xFFU, qhb  = qhvw >> 8;

            float w1a = sc0 * (float)((int)((ql0a & 0xFU) | (((qha >> 0) & 3U) << 4)) - 32);
            float w1b = sc0 * (float)((int)((ql0b & 0xFU) | (((qhb >> 0) & 3U) << 4)) - 32);
            float w2a = sc2 * (float)((int)((ql1a & 0xFU) | (((qha >> 2) & 3U) << 4)) - 32);
            float w2b = sc2 * (float)((int)((ql1b & 0xFU) | (((qhb >> 2) & 3U) << 4)) - 32);
            float w3a = sc4 * (float)((int)((ql0a >>  4)  | (((qha >> 4) & 3U) << 4)) - 32);
            float w3b = sc4 * (float)((int)((ql0b >>  4)  | (((qhb >> 4) & 3U) << 4)) - 32);
            float w4a = sc6 * (float)((int)((ql1a >>  4)  | (((qha >> 6) & 3U) << 4)) - 32);
            float w4b = sc6 * (float)((int)((ql1b >>  4)  | (((qhb >> 6) & 3U) << 4)) - 32);

            int idx = (b << 8) + h * 128 + 2 * p;
            float2 a0 = *(const float2 *)(s_x0 + idx +  0), b0 = *(const float2 *)(s_x1 + idx +  0);
            float2 a1 = *(const float2 *)(s_x0 + idx + 32), b1 = *(const float2 *)(s_x1 + idx + 32);
            float2 a2 = *(const float2 *)(s_x0 + idx + 64), b2 = *(const float2 *)(s_x1 + idx + 64);
            float2 a3 = *(const float2 *)(s_x0 + idx + 96), b3 = *(const float2 *)(s_x1 + idx + 96);

            float s0 = w1a * a0.x + w1b * a0.y + w2a * a1.x + w2b * a1.y
                     + w3a * a2.x + w3b * a2.y + w4a * a3.x + w4b * a3.y;
            float s1 = w1a * b0.x + w1b * b0.y + w2a * b1.x + w2b * b1.y
                     + w3a * b2.x + w3b * b2.y + w4a * b3.x + w4b * b3.y;
            acc0 = fmaf(d, s0, acc0);
            acc1 = fmaf(d, s1, acc1);
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            y0[row] = acc0 * scale;
            y1[row] = acc1 * scale;
        }
    }
}

/* Fused B=3 Multi-Warp 1-pass uint16_t-packed Q6_K GEMV for MTP --mtp 2 (reads 398 MiB ONCE for 3 tokens!) */
__global__ void gemv_q6k_b3_kernel(const uint8_t * __restrict__ W,
                                   const float * __restrict__ x0,
                                   const float * __restrict__ x1,
                                   const float * __restrict__ x2,
                                   float * __restrict__ y0,
                                   float * __restrict__ y1,
                                   float * __restrict__ y2,
                                   int M, int K, size_t row_bytes, float scale) {
    __shared__ float s_x0[Q4_D_MODEL];
    __shared__ float s_x1[Q4_D_MODEL];
    __shared__ float s_x2[Q4_D_MODEL];

    const int tid = threadIdx.x;
    const float4 *x0_4 = (const float4 *)x0;
    const float4 *x1_4 = (const float4 *)x1;
    const float4 *x2_4 = (const float4 *)x2;
    float4 *sx0_4 = (float4 *)s_x0, *sx1_4 = (float4 *)s_x1, *sx2_4 = (float4 *)s_x2;
    sx0_4[tid] = x0_4[tid]; sx0_4[tid + 256] = x0_4[tid + 256];
    sx1_4[tid] = x1_4[tid]; sx1_4[tid + 256] = x1_4[tid + 256];
    sx2_4[tid] = x2_4[tid]; sx2_4[tid + 256] = x2_4[tid + 256];
    __syncthreads();

    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int h        = lane >> 4;
    const int p        = lane & 15;
    const int is       = p >> 3;
    const int base_row = blockIdx.x * 16 + warp_id * 2;
    const int nb       = K >> 8;

    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = base_row + r;
        if (row >= M) break;
        const uint8_t *rp = W + (size_t)row * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rp + (size_t)b * 210;
            float d = load_f16_u8(blk + 208);
            const uint16_t ql0w = *(const uint16_t *)(blk + h * 64 + 2 * p);
            const uint16_t ql1w = *(const uint16_t *)(blk + h * 64 + 32 + 2 * p);
            const uint16_t qhvw = *(const uint16_t *)(blk + 128 + h * 32 + 2 * p);
            const int8_t  *sc   = (const int8_t *)(blk + 192 + h * 8);
            const float sc0 = (float)sc[is + 0], sc2 = (float)sc[is + 2];
            const float sc4 = (float)sc[is + 4], sc6 = (float)sc[is + 6];

            uint32_t ql0a = ql0w & 0xFFU, ql0b = ql0w >> 8;
            uint32_t ql1a = ql1w & 0xFFU, ql1b = ql1w >> 8;
            uint32_t qha  = qhvw & 0xFFU, qhb  = qhvw >> 8;

            int idx = (b << 8) + h * 128 + 2 * p;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            {
                float wa = sc0 * (float)((int)((ql0a & 0xFU) | (((qha >> 0) & 3U) << 4)) - 32);
                float wb = sc0 * (float)((int)((ql0b & 0xFU) | (((qhb >> 0) & 3U) << 4)) - 32);
                float2 v0 = *(const float2 *)(s_x0 + idx);
                float2 v1 = *(const float2 *)(s_x1 + idx);
                float2 v2 = *(const float2 *)(s_x2 + idx);
                s0 = fmaf(wa, v0.x, fmaf(wb, v0.y, s0));
                s1 = fmaf(wa, v1.x, fmaf(wb, v1.y, s1));
                s2 = fmaf(wa, v2.x, fmaf(wb, v2.y, s2));
            }
            {
                float wa = sc2 * (float)((int)((ql1a & 0xFU) | (((qha >> 2) & 3U) << 4)) - 32);
                float wb = sc2 * (float)((int)((ql1b & 0xFU) | (((qhb >> 2) & 3U) << 4)) - 32);
                float2 v0 = *(const float2 *)(s_x0 + idx + 32);
                float2 v1 = *(const float2 *)(s_x1 + idx + 32);
                float2 v2 = *(const float2 *)(s_x2 + idx + 32);
                s0 = fmaf(wa, v0.x, fmaf(wb, v0.y, s0));
                s1 = fmaf(wa, v1.x, fmaf(wb, v1.y, s1));
                s2 = fmaf(wa, v2.x, fmaf(wb, v2.y, s2));
            }
            {
                float wa = sc4 * (float)((int)((ql0a >> 4) | (((qha >> 4) & 3U) << 4)) - 32);
                float wb = sc4 * (float)((int)((ql0b >> 4) | (((qhb >> 4) & 3U) << 4)) - 32);
                float2 v0 = *(const float2 *)(s_x0 + idx + 64);
                float2 v1 = *(const float2 *)(s_x1 + idx + 64);
                float2 v2 = *(const float2 *)(s_x2 + idx + 64);
                s0 = fmaf(wa, v0.x, fmaf(wb, v0.y, s0));
                s1 = fmaf(wa, v1.x, fmaf(wb, v1.y, s1));
                s2 = fmaf(wa, v2.x, fmaf(wb, v2.y, s2));
            }
            {
                float wa = sc6 * (float)((int)((ql1a >> 4) | (((qha >> 6) & 3U) << 4)) - 32);
                float wb = sc6 * (float)((int)((ql1b >> 4) | (((qhb >> 6) & 3U) << 4)) - 32);
                float2 v0 = *(const float2 *)(s_x0 + idx + 96);
                float2 v1 = *(const float2 *)(s_x1 + idx + 96);
                float2 v2 = *(const float2 *)(s_x2 + idx + 96);
                s0 = fmaf(wa, v0.x, fmaf(wb, v0.y, s0));
                s1 = fmaf(wa, v1.x, fmaf(wb, v1.y, s1));
                s2 = fmaf(wa, v2.x, fmaf(wb, v2.y, s2));
            }
            acc0 = fmaf(d, s0, acc0);
            acc1 = fmaf(d, s1, acc1);
            acc2 = fmaf(d, s2, acc2);
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        if (lane == 0) {
            y0[row] = acc0 * scale;
            y1[row] = acc1 * scale;
            y2[row] = acc2 * scale;
        }
    }
}

extern "C" void q4_cuda_gemv_q6k_b3(const void *d_W, const float *d_x0, const float *d_x1, const float *d_x2,
                                    float *d_y0, float *d_y1, float *d_y2,
                                    int M, int K, float scale, cudaStream_t stream) {
    size_t row_bytes = (size_t)(K / 256) * 210;
    int blocks = (M + 15) / 16;
    gemv_q6k_b3_kernel<<<blocks, 256, 0, stream>>>((const uint8_t *)d_W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale);
}

extern "C" void q4_cuda_gemv_q6k_b2(const void *d_W, const float *d_x0, const float *d_x1,
                                    float *d_y0, float *d_y1, int M, int K, float scale, cudaStream_t stream) {
    size_t row_bytes = (size_t)(K / 256) * 210;
    int blocks = (M + 15) / 16;
    gemv_q6k_b2_kernel<<<blocks, 256, 0, stream>>>((const uint8_t *)d_W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale);
}

template <int WTYPE>
__global__ void gemv_warp_b2_kernel(const uint8_t * __restrict__ W,
                                    const float * __restrict__ x0,
                                    const float * __restrict__ x1,
                                    float * __restrict__ y0,
                                    float * __restrict__ y1,
                                    int M, int K, size_t row_bytes, float scale) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= M) return;

    const uint8_t *rp = W + (size_t)row * row_bytes;
    float s0 = 0.0f, s1 = 0.0f;
    if      constexpr (WTYPE == Q4_TYPE_Q8_0)  dot_row_q8_0_b2(rp, x0, x1, K, lane, &s0, &s1);
    else if constexpr (WTYPE == Q4_TYPE_Q4_K)  dot_row_q4_k_b2(rp, x0, x1, K, lane, &s0, &s1);
    else if constexpr (WTYPE == Q4_TYPE_BF16)  dot_row_bf16_b2(rp, x0, x1, K, lane, &s0, &s1);
    else if constexpr (WTYPE == Q4_TYPE_F16)   dot_row_f16_b2 (rp, x0, x1, K, lane, &s0, &s1);
    else if constexpr (WTYPE == Q4_TYPE_F32)   dot_row_f32_b2 (rp, x0, x1, K, lane, &s0, &s1);
    else if constexpr (WTYPE == Q4_TYPE_T3_2)  dot_row_t3_2_b2(rp, x0, x1, K, lane, &s0, &s1);
    else if constexpr (WTYPE == Q4_TYPE_P5_1)  dot_row_p5_1_b2(rp, x0, x1, K, lane, &s0, &s1);
    else if constexpr (WTYPE == Q4_TYPE_U27_1) dot_row_u27_1_b2(rp, x0, x1, K, lane, &s0, &s1);
    else if constexpr (WTYPE == Q4_TYPE_U81_1) dot_row_u81_1_b2(rp, x0, x1, K, lane, &s0, &s1);

    if (lane == 0) {
        y0[row] = s0 * scale;
        y1[row] = s1 * scale;
    }
}

extern "C" void q4_cuda_gemv_b2(const void *d_W, uint16_t w_type, const float *d_x0, const float *d_x1,
                                float *d_y0, float *d_y1, int M, int K, float scale, cudaStream_t stream) {
    if (w_type == Q4_TYPE_Q6_K && K == Q4_D_MODEL) {
        q4_cuda_gemv_q6k_b2(d_W, d_x0, d_x1, d_y0, d_y1, M, K, scale, stream);
        return;
    }
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(K / (int)bs) * (size_t)ts;
    int blocks = (M + 3) / 4;
    const uint8_t *W = (const uint8_t *)d_W;

    switch (w_type) {
        case Q4_TYPE_Q8_0:  gemv_warp_b2_kernel<Q4_TYPE_Q8_0> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale); break;
        case Q4_TYPE_Q4_K:  gemv_warp_b2_kernel<Q4_TYPE_Q4_K> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale); break;
        case Q4_TYPE_BF16:  gemv_warp_b2_kernel<Q4_TYPE_BF16> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale); break;
        case Q4_TYPE_F16:   gemv_warp_b2_kernel<Q4_TYPE_F16>  <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale); break;
        case Q4_TYPE_F32:   gemv_warp_b2_kernel<Q4_TYPE_F32>  <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale); break;
        case Q4_TYPE_T3_2:  gemv_warp_b2_kernel<Q4_TYPE_T3_2> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale); break;
        case Q4_TYPE_P5_1:  gemv_warp_b2_kernel<Q4_TYPE_P5_1> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale); break;
        case Q4_TYPE_U27_1: gemv_warp_b2_kernel<Q4_TYPE_U27_1><<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale); break;
        case Q4_TYPE_U81_1: gemv_warp_b2_kernel<Q4_TYPE_U81_1><<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_y0, d_y1, M, K, row_bytes, scale); break;
        default:
            q4_cuda_gemv(d_W, w_type, d_x0, d_y0, M, K, scale, stream);
            q4_cuda_gemv(d_W, w_type, d_x1, d_y1, M, K, scale, stream);
            break;
    }
}

extern "C" void q4_cuda_gemv(const void *d_W, uint16_t w_type, const float *d_x, float *d_y,
                             int M, int K, float scale, cudaStream_t stream) {
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(K / (int)bs) * (size_t)ts;
    int blocks = (M + 3) / 4;
    const uint8_t *W = (const uint8_t *)d_W;

    switch (w_type) {
        case Q4_TYPE_Q8_0:   gemv_warp_kernel<Q4_TYPE_Q8_0>  <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_Q4_K:   gemv_warp_kernel<Q4_TYPE_Q4_K>  <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_Q6_K:
            if (K == Q4_D_MODEL) {
                int blocks16 = (M + 15) / 16;
                gemv_q6k_multiwarp_kernel<<<blocks16, 256, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale);
            } else {
                gemv_warp_kernel<Q4_TYPE_Q6_K><<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale);
            }
            break;
        case Q4_TYPE_IQ4_XS: gemv_warp_kernel<Q4_TYPE_IQ4_XS><<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_IQ3_S:  gemv_warp_kernel<Q4_TYPE_IQ3_S> <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_IQ4_NL: gemv_warp_kernel<Q4_TYPE_IQ4_NL><<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_BF16:   gemv_warp_kernel<Q4_TYPE_BF16>  <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_F16:    gemv_warp_kernel<Q4_TYPE_F16>   <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_F32:    gemv_warp_kernel<Q4_TYPE_F32>   <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_T3_2:   gemv_warp_kernel<Q4_TYPE_T3_2>  <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_P5_1:   gemv_warp_kernel<Q4_TYPE_P5_1>  <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_U27_1:  gemv_warp_kernel<Q4_TYPE_U27_1> <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        case Q4_TYPE_U81_1:  gemv_warp_kernel<Q4_TYPE_U81_1> <<<blocks, 128, 0, stream>>>(W, d_x, d_y, M, K, row_bytes, scale); break;
        default: fprintf(stderr, "q4_cuda_gemv: unsupported type %u\n", w_type); break;
    }
}

/* ============================================================================
 * 3. Hyper-Connections (4 streams x 2048)
 * ============================================================================ */

__global__ void hc_grouped_rmsnorm_kernel(const float * __restrict__ in,
                                          const float * __restrict__ gamma,
                                          float * __restrict__ out, float eps) {
    /* 4 blocks (one per HC stream c=0..3), 256 threads/block (8 elems/thread) */
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const float *x = in + c * Q4_D_MODEL;
    const float *g = gamma + c * Q4_D_MODEL;
    float *y       = out + c * Q4_D_MODEL;

    float ss = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) ss = smem[tid];
    else ss = 0.0f;
    if (tid < 32) {
        ss = warp_reduce_sum(ss);
        if (tid == 0) smem[0] = rsqrtf(ss / (float)Q4_D_MODEL + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = tid; i < Q4_D_MODEL; i += 256) {
        y[i] = x[i] * inv_rms * g[i];
    }
}

extern "C" void q4_cuda_hc_grouped_rmsnorm(const float *d_in, const float *d_gamma,
                                           float *d_out, float eps, cudaStream_t stream) {
    hc_grouped_rmsnorm_kernel<<<Q4_HC_COUNT, 256, 0, stream>>>(d_in, d_gamma, d_out, eps);
}

__global__ void silu_inplace_kernel(float * __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = dev_silu(x[i]);
}

extern "C" void q4_cuda_silu_inplace(float *d_x, int n, cudaStream_t stream) {
    silu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(d_x, n);
}

__global__ void hc_pre_gated_mean_kernel(const float * __restrict__ xn,
                                         const float * __restrict__ gate,
                                         float * __restrict__ mixed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q4_D_MODEL) return;
    float s = 0.0f;
    #pragma unroll
    for (int c = 0; c < Q4_HC_COUNT; c++) {
        int idx = c * Q4_D_MODEL + i;
        s = fmaf(xn[idx], dev_sigmoid(gate[idx]), s);
    }
    mixed[i] = s * 0.25f;
}

extern "C" void q4_cuda_hc_pre_gated_mean(const float *d_xn, const float *d_gate,
                                          float *d_mixed, cudaStream_t stream) {
    hc_pre_gated_mean_kernel<<<Q4_D_MODEL / 256, 256, 0, stream>>>(d_xn, d_gate, d_mixed);
}

__global__ void hc_combine_kernel(float * __restrict__ res_hc,
                                  const float * __restrict__ block_out,
                                  const float * __restrict__ inject4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q4_D_MODEL) return;
    float b = block_out[i];
    #pragma unroll
    for (int c = 0; c < Q4_HC_COUNT; c++) {
        float w = 2.0f * dev_sigmoid(inject4[c]);
        res_hc[c * Q4_D_MODEL + i] = fmaf(w, b, res_hc[c * Q4_D_MODEL + i]);
    }
}

extern "C" void q4_cuda_hc_combine(float *d_res_hc, const float *d_block_out,
                                   const float *d_inject4, cudaStream_t stream) {
    hc_combine_kernel<<<Q4_D_MODEL / 256, 256, 0, stream>>>(d_res_hc, d_block_out, d_inject4);
}

/* ============================================================================
 * 4. PLE Module (Layer 1 only)
 * ============================================================================ */

__global__ void ple_gated_value_kernel(const float * __restrict__ key,
                                       const float * __restrict__ val,
                                       const float * __restrict__ hidden,
                                       const float * __restrict__ norm_key,
                                       const float * __restrict__ norm_query,
                                       float * __restrict__ gated,
                                       float eps) {
    /* 4 blocks (one per HC stream c=0..3), 256 threads/block */
    const int c   = blockIdx.x;
    const int tid = threadIdx.x;
    const float *k  = key        + c * Q4_D_MODEL;
    const float *h  = hidden     + c * Q4_D_MODEL;
    const float *gk = norm_key   + c * Q4_D_MODEL;
    const float *gq = norm_query + c * Q4_D_MODEL;
    float *out      = gated      + c * Q4_D_MODEL;

    float ssk = 0.0f, ssh = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) {
        ssk = fmaf(k[i], k[i], ssk);
        ssh = fmaf(h[i], h[i], ssh);
    }
    ssk = warp_reduce_sum(ssk);
    ssh = warp_reduce_sum(ssh);

    __shared__ float smem_k[8], smem_h[8], inv_k, inv_h, gate_c;
    if ((tid & 31) == 0) {
        smem_k[tid >> 5] = ssk;
        smem_h[tid >> 5] = ssh;
    }
    __syncthreads();
    if (tid < 32) {
        float vk = (tid < 8) ? smem_k[tid] : 0.0f;
        float vh = (tid < 8) ? smem_h[tid] : 0.0f;
        vk = warp_reduce_sum(vk);
        vh = warp_reduce_sum(vh);
        if (tid == 0) {
            inv_k = rsqrtf(vk / (float)Q4_D_MODEL + eps);
            inv_h = rsqrtf(vh / (float)Q4_D_MODEL + eps);
        }
    }
    __syncthreads();

    float dot = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) {
        float kn = k[i] * inv_k * gk[i];
        float qn = h[i] * inv_h * gq[i];
        dot = fmaf(kn, qn, dot);
    }
    dot = warp_reduce_sum(dot);
    if ((tid & 31) == 0) smem_k[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float vd = (tid < 8) ? smem_k[tid] : 0.0f;
        vd = warp_reduce_sum(vd);
        if (tid == 0) {
            float s = vd * rsqrtf((float)Q4_D_MODEL);
            float mag = sqrtf(fmaxf(fabsf(s), 1.0e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            gate_c = dev_sigmoid(sgn * mag);
        }
    }
    __syncthreads();

    float gval = gate_c;
    for (int i = tid; i < Q4_D_MODEL; i += 256) {
        out[i] = val[i] * gval;
    }
}

extern "C" void q4_cuda_ple_gated_value(const float *d_key, const float *d_val, const float *d_hidden,
                                        const float *d_norm_key, const float *d_norm_query,
                                        float *d_gated, float eps, cudaStream_t stream) {
    ple_gated_value_kernel<<<Q4_HC_COUNT, 256, 0, stream>>>(
        d_key, d_val, d_hidden, d_norm_key, d_norm_query, d_gated, eps);
}

__global__ void ple_dilated_conv_add_kernel(float * __restrict__ res_hc,
                                            const float * __restrict__ gated,
                                            const float * __restrict__ normed,
                                            const __half * __restrict__ conv_w,
                                            const float *hist_in,
                                            float *hist_out) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= Q4_HC_DIM) return;

    float cur = normed[ch];
    float h0 = hist_in[0 * Q4_HC_DIM + ch]; /* t-9 */
    float h3 = hist_in[3 * Q4_HC_DIM + ch]; /* t-6 */
    float h6 = hist_in[6 * Q4_HC_DIM + ch]; /* t-3 */

    const __half *w = conv_w + ch * 4;
    float acc = __half2float(w[0]) * h0
              + __half2float(w[1]) * h3
              + __half2float(w[2]) * h6
              + __half2float(w[3]) * cur;

    /* Roll 9-frame history left by 1 (safe when hist_in == hist_out OR hist_in != hist_out!) */
    #pragma unroll
    for (int f = 0; f < 8; f++) {
        hist_out[f * Q4_HC_DIM + ch] = hist_in[(f + 1) * Q4_HC_DIM + ch];
    }
    hist_out[8 * Q4_HC_DIM + ch] = cur;

    res_hc[ch] += gated[ch] + dev_silu(acc);
}

extern "C" void q4_cuda_ple_conv_add_io(float *d_res_hc, const float *d_gated,
                                        const float *d_norm_conv, const void *d_conv_w_f16,
                                        const float *d_ple_hist_in, float *d_ple_hist_out,
                                        float *d_tmp_normed, float eps, cudaStream_t stream) {
    hc_grouped_rmsnorm_kernel<<<Q4_HC_COUNT, 256, 0, stream>>>(d_gated, d_norm_conv, d_tmp_normed, eps);
    ple_dilated_conv_add_kernel<<<Q4_HC_DIM / 256, 256, 0, stream>>>(
        d_res_hc, d_gated, d_tmp_normed, (const __half *)d_conv_w_f16, d_ple_hist_in, d_ple_hist_out);
}

extern "C" void q4_cuda_ple_conv_add(float *d_res_hc, const float *d_gated,
                                     const float *d_norm_conv, const void *d_conv_w_f16,
                                     float *d_ple_hist_9x8192, float *d_tmp_normed,
                                     float eps, cudaStream_t stream) {
    q4_cuda_ple_conv_add_io(d_res_hc, d_gated, d_norm_conv, d_conv_w_f16,
                            d_ple_hist_9x8192, d_ple_hist_9x8192, d_tmp_normed, eps, stream);
}

/* ============================================================================
 * 5. Gated DeltaNet / Recurrent SSM (30 layers, supports zero-copy ping-pong IO!)
 * ============================================================================ */

__global__ void ssm_conv_silu_kernel(const float * __restrict__ qkv_raw,
                                     const float *conv_in,
                                     float *conv_out,
                                     const float * __restrict__ conv_w,
                                     float * __restrict__ qkv_out) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= Q4_SSM_CONV_DIM) return;

    float h0 = conv_in[0 * Q4_SSM_CONV_DIM + ch];
    float h1 = conv_in[1 * Q4_SSM_CONV_DIM + ch];
    float h2 = conv_in[2 * Q4_SSM_CONV_DIM + ch];
    float cur = qkv_raw[ch];

    const float *w = conv_w + ch * 4;
    float y = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * cur;

    conv_out[0 * Q4_SSM_CONV_DIM + ch] = h1;
    conv_out[1 * Q4_SSM_CONV_DIM + ch] = h2;
    conv_out[2 * Q4_SSM_CONV_DIM + ch] = cur;

    qkv_out[ch] = dev_silu(y);
}

extern "C" void q4_cuda_ssm_conv_silu_io(const float *d_qkv_raw, const float *d_conv_in,
                                         float *d_conv_out, const float *d_conv_w_f32,
                                         float *d_qkv_out, cudaStream_t stream) {
    ssm_conv_silu_kernel<<<Q4_SSM_CONV_DIM / 256, 256, 0, stream>>>(
        d_qkv_raw, d_conv_in, d_conv_out, d_conv_w_f32, d_qkv_out);
}

extern "C" void q4_cuda_ssm_conv_silu(const float *d_qkv_raw, float *d_conv_state_3x8192,
                                      const float *d_conv_w_f32, float *d_qkv_out, cudaStream_t stream) {
    q4_cuda_ssm_conv_silu_io(d_qkv_raw, d_conv_state_3x8192, d_conv_state_3x8192, d_conv_w_f32, d_qkv_out, stream);
}

__global__ void ssm_l2_norm_qk_kernel(float * __restrict__ qkv, float eps) {
    /* 32 blocks: 0..15 = Q heads (128 elems), 16..31 = K heads (128 elems); 1 warp/block */
    int h = blockIdx.x;
    int lane = threadIdx.x;
    float *v = qkv + h * Q4_SSM_STATE_DIM;

    float v0 = v[lane +  0], v1 = v[lane + 32], v2 = v[lane + 64], v3 = v[lane + 96];
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    ss = warp_reduce_sum(ss);
    float inv = rsqrtf(__shfl_sync(0xFFFFFFFFU, ss, 0) + eps);
    v[lane +  0] = v0 * inv;
    v[lane + 32] = v1 * inv;
    v[lane + 64] = v2 * inv;
    v[lane + 96] = v3 * inv;
}

extern "C" void q4_cuda_ssm_l2_norm_qk(float *d_qkv_out, float eps, cudaStream_t stream) {
    ssm_l2_norm_qk_kernel<<<32, 32, 0, stream>>>(d_qkv_out, eps);
}

__global__ void ssm_deltanet_step_kernel(const float * __restrict__ qkv,
                                         const float * __restrict__ ba,
                                         const float * __restrict__ dt_bias,
                                         const float * __restrict__ ssm_a,
                                         const float *state_in,
                                         float *state_out,
                                         float * __restrict__ out_all) {
    /* 32 blocks (one per V-head hv=0..31), 128 threads/block = 4 warps/block */
    const int hv = blockIdx.x;
    const int hk = hv % Q4_SSM_N_K_HEADS;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const float *q_h = qkv + hk * Q4_SSM_STATE_DIM;
    const float *k_h = qkv + (Q4_SSM_N_K_HEADS + hk) * Q4_SSM_STATE_DIM;
    const float *v_h = qkv + (2 * Q4_SSM_N_K_HEADS) * Q4_SSM_STATE_DIM + hv * Q4_SSM_STATE_DIM;

    __shared__ float s_q[128], s_k[128];
    s_q[tid] = q_h[tid];
    s_k[tid] = k_h[tid];
    __syncthreads();

    float beta  = dev_sigmoid(ba[hv]);
    float g     = dev_softplus(ba[Q4_SSM_N_V_HEADS + hv] + dt_bias[hv]) * ssm_a[hv];
    float decay = expf(g);
    const float q_scale = rsqrtf((float)Q4_SSM_STATE_DIM);

    float k0 = s_k[lane +  0], k1 = s_k[lane + 32], k2 = s_k[lane + 64], k3 = s_k[lane + 96];
    float q0 = s_q[lane +  0], q1 = s_q[lane + 32], q2 = s_q[lane + 64], q3 = s_q[lane + 96];

    const float *S_in  = state_in  + (size_t)hv * (Q4_SSM_STATE_DIM * Q4_SSM_STATE_DIM);
    float       *S_out = state_out + (size_t)hv * (Q4_SSM_STATE_DIM * Q4_SSM_STATE_DIM);
    float       *o     = out_all   + (size_t)hv * Q4_SSM_STATE_DIM;

    for (int j = warp_id; j < Q4_SSM_STATE_DIM; j += 4) {
        const float *row_in  = S_in  + j * Q4_SSM_STATE_DIM;
        float       *row_out = S_out + j * Q4_SSM_STATE_DIM;
        float s0 = row_in[lane +  0] * decay;
        float s1 = row_in[lane + 32] * decay;
        float s2 = row_in[lane + 64] * decay;
        float s3 = row_in[lane + 96] * decay;

        float pred = warp_reduce_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        pred = __shfl_sync(0xFFFFFFFFU, pred, 0);

        float delta = (v_h[j] - pred) * beta;
        s0 = fmaf(delta, k0, s0);
        s1 = fmaf(delta, k1, s1);
        s2 = fmaf(delta, k2, s2);
        s3 = fmaf(delta, k3, s3);

        row_out[lane +  0] = s0;
        row_out[lane + 32] = s1;
        row_out[lane + 64] = s2;
        row_out[lane + 96] = s3;

        float out_j = warp_reduce_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3);
        if (lane == 0) o[j] = out_j * q_scale;
    }
}

extern "C" void q4_cuda_ssm_deltanet_step_io(const float *d_qkv, const float *d_ba,
                                             const float *d_dt_bias, const float *d_ssm_a,
                                             const float *d_state_in, float *d_state_out,
                                             float *d_out_32x128, cudaStream_t stream) {
    ssm_deltanet_step_kernel<<<Q4_SSM_N_V_HEADS, 128, 0, stream>>>(
        d_qkv, d_ba, d_dt_bias, d_ssm_a, d_state_in, d_state_out, d_out_32x128);
}

extern "C" void q4_cuda_ssm_deltanet_step(const float *d_qkv, const float *d_ba,
                                          const float *d_dt_bias, const float *d_ssm_a,
                                          float *d_state_32x128x128, float *d_out_32x128,
                                          cudaStream_t stream) {
    q4_cuda_ssm_deltanet_step_io(d_qkv, d_ba, d_dt_bias, d_ssm_a,
                                 d_state_32x128x128, d_state_32x128x128, d_out_32x128, stream);
}

/* MTP blk.40 input preparation: concat [RMSNorm(embd, enorm), RMSNorm(h_prev[c], hnorm[c])] per stream c=0..3 */
__global__ void mtp_eh_prep_kernel(const float * __restrict__ embd,
                                   const float * __restrict__ h_prev,
                                   const float * __restrict__ enorm,
                                   const float * __restrict__ hnorm,
                                   float * __restrict__ eh_out,
                                   float eps) {
    /* 4 blocks (one per HC stream c=0..3), 256 threads/block */
    const int c   = blockIdx.x;
    const int tid = threadIdx.x;
    const float *hc = h_prev + c * Q4_D_MODEL;
    const float *hg = hnorm  + c * Q4_D_MODEL;
    float *dst      = eh_out + c * (2 * Q4_D_MODEL);

    float sse = 0.0f, ssh = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) {
        sse = fmaf(embd[i], embd[i], sse);
        ssh = fmaf(hc[i],   hc[i],   ssh);
    }
    sse = warp_reduce_sum(sse);
    ssh = warp_reduce_sum(ssh);
    __shared__ float sm_e[8], sm_h[8], inv_e, inv_h;
    if ((tid & 31) == 0) { sm_e[tid >> 5] = sse; sm_h[tid >> 5] = ssh; }
    __syncthreads();
    if (tid < 32) {
        float ve = (tid < 8) ? sm_e[tid] : 0.0f;
        float vh = (tid < 8) ? sm_h[tid] : 0.0f;
        ve = warp_reduce_sum(ve);
        vh = warp_reduce_sum(vh);
        if (tid == 0) {
            inv_e = rsqrtf(ve / (float)Q4_D_MODEL + eps);
            inv_h = rsqrtf(vh / (float)Q4_D_MODEL + eps);
        }
    }
    __syncthreads();

    for (int i = tid; i < Q4_D_MODEL; i += 256) {
        dst[i]              = embd[i] * inv_e * enorm[i];
        dst[Q4_D_MODEL + i] = hc[i]   * inv_h * hg[i];
    }
}

extern "C" void q4_cuda_mtp_eh_prep(const float *d_embd, const float *d_h_prev,
                                    const float *d_enorm, const float *d_hnorm,
                                    float *d_eh_in_4x4096, float eps, cudaStream_t stream) {
    mtp_eh_prep_kernel<<<Q4_HC_COUNT, 256, 0, stream>>>(d_embd, d_h_prev, d_enorm, d_hnorm, d_eh_in_4x4096, eps);
}

__global__ void ssm_gated_rmsnorm_kernel(const float * __restrict__ in,
                                         const float * __restrict__ z,
                                         const float * __restrict__ norm_w,
                                         float * __restrict__ out, float eps) {
    /* 32 blocks (one per V-head), 1 warp = 32 lanes (4 elems/lane) */
    int hv   = blockIdx.x;
    int lane = threadIdx.x;
    const float *x = in + hv * 128;
    const float *g = z  + hv * 128;
    float *y       = out + hv * 128;

    float v0 = x[lane +  0], v1 = x[lane + 32], v2 = x[lane + 64], v3 = x[lane + 96];
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    ss = warp_reduce_sum(ss);
    float inv = rsqrtf(__shfl_sync(0xFFFFFFFFU, ss, 0) * (1.0f / 128.0f) + eps);

    /* Qwen4 GDN uses SIGMOID output gate (differs from Qwen3.5 SiLU!) */
    y[lane +  0] = (v0 * inv * norm_w[lane +  0]) * dev_sigmoid(g[lane +  0]);
    y[lane + 32] = (v1 * inv * norm_w[lane + 32]) * dev_sigmoid(g[lane + 32]);
    y[lane + 64] = (v2 * inv * norm_w[lane + 64]) * dev_sigmoid(g[lane + 64]);
    y[lane + 96] = (v3 * inv * norm_w[lane + 96]) * dev_sigmoid(g[lane + 96]);
}

extern "C" void q4_cuda_ssm_gated_rmsnorm(const float *d_in, const float *d_z,
                                          const float *d_norm_w, float *d_out,
                                          float eps, cudaStream_t stream) {
    ssm_gated_rmsnorm_kernel<<<Q4_SSM_N_V_HEADS, 32, 0, stream>>>(d_in, d_z, d_norm_w, d_out, eps);
}

/* ============================================================================
 * 6. Full Attention (16 Q heads, 2 KV heads, head_dim=256, Partial NeoX RoPE 64)
 *    Supports FP16 (512 B/vec) & INT8 Q8_0 (272 B/vec) + Group-Shared Split-K FlashDecoding!
 * ============================================================================ */

struct __align__(16) Q4KVQ8Vec {
    int8_t qs[Q4_HEAD_DIM];
    __half d[Q4_HEAD_DIM / 32];
};

template <bool KV_INT8>
__device__ __forceinline__ void write_kv_vec(void * __restrict__ k_cache,
                                             void * __restrict__ v_cache,
                                             int pos, int hk, int tid,
                                             float k_val, float v_val) {
    if constexpr (!KV_INT8) {
        size_t base = ((size_t)pos * Q4_N_KV_HEADS + (size_t)hk) * Q4_HEAD_DIM;
        ((__half *)k_cache)[base + tid] = __float2half(k_val);
        ((__half *)v_cache)[base + tid] = __float2half(v_val);
    } else {
        size_t v_idx = (size_t)pos * Q4_N_KV_HEADS + (size_t)hk;
        Q4KVQ8Vec *kc = ((Q4KVQ8Vec *)k_cache) + v_idx;
        Q4KVQ8Vec *vc = ((Q4KVQ8Vec *)v_cache) + v_idx;
        const int grp  = tid >> 5;
        const int lane = tid & 31;

        float kmax = __shfl_sync(0xFFFFFFFFU, warp_reduce_max(fabsf(k_val)), 0);
        float kinv = (kmax > 1.0e-12f) ? (127.0f / kmax) : 0.0f;
        int   kq   = __float2int_rn(k_val * kinv);
        kq = (kq < -127) ? -127 : ((kq > 127) ? 127 : kq);
        kc->qs[tid] = (int8_t)kq;
        if (lane == 0) kc->d[grp] = __float2half(kmax * (1.0f / 127.0f));

        float vmax = __shfl_sync(0xFFFFFFFFU, warp_reduce_max(fabsf(v_val)), 0);
        float vinv = (vmax > 1.0e-12f) ? (127.0f / vmax) : 0.0f;
        int   vq   = __float2int_rn(v_val * vinv);
        vq = (vq < -127) ? -127 : ((vq > 127) ? 127 : vq);
        vc->qs[tid] = (int8_t)vq;
        if (lane == 0) vc->d[grp] = __float2half(vmax * (1.0f / 127.0f));
    }
}

template <bool KV_INT8>
__global__ void attn_prep_rope_kv_kernel(const float * __restrict__ qfull,
                                         const float * __restrict__ k_in,
                                         const float * __restrict__ v_in,
                                         const float * __restrict__ q_norm,
                                         const float * __restrict__ k_norm,
                                         float * __restrict__ q_out,
                                         float * __restrict__ gate_out,
                                         void * __restrict__ k_cache,
                                         void * __restrict__ v_cache,
                                         int pos, float eps) {
    /* 18 blocks: 0..15 = Q heads (from interleaved qfull), 16..17 = KV heads; 256 threads/block */
    const int bid = blockIdx.x;
    const int tid = threadIdx.x; /* 0..255 */

    if (bid < Q4_N_HEADS) {
        int h = bid;
        /* Qcur_full interleaves [Q_h (256), gate_h (256)] per head! */
        float qv = qfull[h * 512 + tid];
        gate_out[h * 256 + tid] = qfull[h * 512 + 256 + tid];

        float ss = warp_reduce_sum(qv * qv);
        __shared__ float smem[8], qbuf[256];
        if ((tid & 31) == 0) smem[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? smem[tid] : 0.0f;
            v = warp_reduce_sum(v);
            if (tid == 0) smem[0] = rsqrtf(v * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        qbuf[tid] = qv * smem[0] * q_norm[tid];
        __syncthreads();

        /* Partial NeoX RoPE on dims [0..63] (pair (i, i+32)); dims [64..255] pass through */
        if (tid < 32) {
            float freq = expf((float)(-2 * tid) * (16.11809565095832f / (float)Q4_ROPE_DIM)); /* ln(1e7) */
            float ang  = (float)pos * freq;
            float s, c;
            __sincosf(ang, &s, &c);
            float x0 = qbuf[tid], x1 = qbuf[tid + 32];
            q_out[h * 256 + tid]      = x0 * c - x1 * s;
            q_out[h * 256 + tid + 32] = x0 * s + x1 * c;
        } else if (tid >= 64) {
            q_out[h * 256 + tid] = qbuf[tid];
        }
    } else {
        int kh = bid - Q4_N_HEADS; /* 0 or 1 */
        float kv = k_in[kh * 256 + tid];
        float vv = v_in[kh * 256 + tid];

        float ss = warp_reduce_sum(kv * kv);
        __shared__ float smem[8], kbuf[256];
        if ((tid & 31) == 0) smem[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? smem[tid] : 0.0f;
            v = warp_reduce_sum(v);
            if (tid == 0) smem[0] = rsqrtf(v * (1.0f / 256.0f) + eps);
        }
        __syncthreads();
        kbuf[tid] = kv * smem[0] * k_norm[tid];
        __syncthreads();

        if (tid < 32) {
            float freq = expf((float)(-2 * tid) * (16.11809565095832f / (float)Q4_ROPE_DIM)); /* ln(1e7) */
            float ang  = (float)pos * freq;
            float s, c;
            __sincosf(ang, &s, &c);
            float x0 = kbuf[tid], x1 = kbuf[tid + 32];
            kbuf[tid]      = x0 * c - x1 * s;
            kbuf[tid + 32] = x0 * s + x1 * c;
        }
        __syncthreads();
        write_kv_vec<KV_INT8>(k_cache, v_cache, pos, kh, tid, kbuf[tid], vv);
    }
}

extern "C" void q4_cuda_attn_prep_rope_kv(const float *d_qfull, const float *d_k_in, const float *d_v_in,
                                          const float *d_q_norm, const float *d_k_norm,
                                          float *d_q_out, float *d_gate_out,
                                          void *d_k_cache, void *d_v_cache,
                                          uint16_t kv_type, int pos, float eps, cudaStream_t stream) {
    if (kv_type == Q4_TYPE_Q8_0) {
        attn_prep_rope_kv_kernel<true><<<Q4_N_HEADS + Q4_N_KV_HEADS, 256, 0, stream>>>(
            d_qfull, d_k_in, d_v_in, d_q_norm, d_k_norm, d_q_out, d_gate_out,
            d_k_cache, d_v_cache, pos, eps);
    } else {
        attn_prep_rope_kv_kernel<false><<<Q4_N_HEADS + Q4_N_KV_HEADS, 256, 0, stream>>>(
            d_qfull, d_k_in, d_v_in, d_q_norm, d_k_norm, d_q_out, d_gate_out,
            d_k_cache, d_v_cache, pos, eps);
    }
}

template <bool KV_INT8>
__device__ __forceinline__ void load_kv_tile16(const void * __restrict__ k_cache,
                                               const void * __restrict__ v_cache,
                                               __half2 s_K[16][128],
                                               __half2 s_V[16][128],
                                               int hk, int p0, int n_p,
                                               int warp_id, int lane) {
    if constexpr (!KV_INT8) {
        const __half *kc = (const __half *)k_cache;
        const __half *vc = (const __half *)v_cache;
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            int r = warp_id + pass * 8;
            if (r < n_p) {
                size_t off = ((size_t)(p0 + r) * Q4_N_KV_HEADS + (size_t)hk) * Q4_HEAD_DIM;
                ((uint4 *)s_K[r])[lane] = ((const uint4 *)(kc + off))[lane];
                ((uint4 *)s_V[r])[lane] = ((const uint4 *)(vc + off))[lane];
            }
        }
    } else {
        const Q4KVQ8Vec *kc = (const Q4KVQ8Vec *)k_cache;
        const Q4KVQ8Vec *vc = (const Q4KVQ8Vec *)v_cache;
        const int blk = lane >> 2;
        #pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            int r = warp_id + pass * 8;
            if (r < n_p) {
                size_t idx = (size_t)(p0 + r) * Q4_N_KV_HEADS + (size_t)hk;
                const Q4KVQ8Vec *kv_k = kc + idx;
                const Q4KVQ8Vec *kv_v = vc + idx;

                int2 qk = ((const int2 *)kv_k->qs)[lane];
                float kd = __shfl_sync(0xFFFFFFFFU, (lane < 8) ? __half2float(kv_k->d[lane]) : 0.0f, blk);
                uint32_t ux = (uint32_t)qk.x, uy = (uint32_t)qk.y;
                union { __half2 h[4]; uint4 u; } uk;
                uk.h[0] = __floats2half2_rn((float)(int8_t)(ux      ) * kd, (float)(int8_t)(ux >>  8) * kd);
                uk.h[1] = __floats2half2_rn((float)(int8_t)(ux >> 16) * kd, (float)(int8_t)(ux >> 24) * kd);
                uk.h[2] = __floats2half2_rn((float)(int8_t)(uy      ) * kd, (float)(int8_t)(uy >>  8) * kd);
                uk.h[3] = __floats2half2_rn((float)(int8_t)(uy >> 16) * kd, (float)(int8_t)(uy >> 24) * kd);
                ((uint4 *)s_K[r])[lane] = uk.u;

                int2 qv = ((const int2 *)kv_v->qs)[lane];
                float vd = __shfl_sync(0xFFFFFFFFU, (lane < 8) ? __half2float(kv_v->d[lane]) : 0.0f, blk);
                uint32_t vx = (uint32_t)qv.x, vy = (uint32_t)qv.y;
                union { __half2 h[4]; uint4 u; } uv;
                uv.h[0] = __floats2half2_rn((float)(int8_t)(vx      ) * vd, (float)(int8_t)(vx >>  8) * vd);
                uv.h[1] = __floats2half2_rn((float)(int8_t)(vx >> 16) * vd, (float)(int8_t)(vx >> 24) * vd);
                uv.h[2] = __floats2half2_rn((float)(int8_t)(vy      ) * vd, (float)(int8_t)(vy >>  8) * vd);
                uv.h[3] = __floats2half2_rn((float)(int8_t)(vy >> 16) * vd, (float)(int8_t)(vy >> 24) * vd);
                ((uint4 *)s_V[r])[lane] = uv.u;
            }
        }
    }
}

/* 4-in-1 Butterfly Warp Sum: reduces 4 independent dot products across 32 lanes in 6 shuffles!
 * Returns sum(d0) in lane 0, sum(d1) in lane 1, sum(d2) in lane 2, sum(d3) in lane 3. */
__device__ __forceinline__ float warp_reduce_sum_4(float d0, float d1, float d2, float d3, int lane) {
    bool o1 = (lane & 1) != 0;
    float s01 = (o1 ? d1 : d0) + __shfl_xor_sync(0xFFFFFFFFU, o1 ? d0 : d1, 1);
    float s23 = (o1 ? d3 : d2) + __shfl_xor_sync(0xFFFFFFFFU, o1 ? d2 : d3, 1);
    bool o2 = (lane & 2) != 0;
    float q = (o2 ? s23 : s01) + __shfl_xor_sync(0xFFFFFFFFU, o2 ? s01 : s23, 2);
    q += __shfl_xor_sync(0xFFFFFFFFU, q, 4);
    q += __shfl_xor_sync(0xFFFFFFFFU, q, 8);
    q += __shfl_xor_sync(0xFFFFFFFFU, q, 16);
    return q;
}

__device__ __forceinline__ void online_softmax_step_scalar(float d_warp_sum, float scale, int lane,
                                                           float &m_run, float &l_run,
                                                           float &out_a, float &out_b) {
    float d = warp_reduce_sum(d_warp_sum);
    float a = 0.0f, b = 0.0f;
    if (lane == 0) {
        float sc = d * scale;
        float mn = fmaxf(m_run, sc);
        a = expf(m_run - mn);
        b = expf(sc - mn);
        l_run = l_run * a + b;
        m_run = mn;
    }
    out_a = __shfl_sync(0xFFFFFFFFU, a, 0);
    out_b = __shfl_sync(0xFFFFFFFFU, b, 0);
}

/* Split-K Group-Shared FlashDecoding (B=1): 4-token QUAD softmax + 15x less KV DRAM traffic! */
template <bool KV_INT8>
__global__ void gqa_decode_splitk_b1_kernel(const float * __restrict__ q,
                                            const void * __restrict__ k_cache,
                                            const void * __restrict__ v_cache,
                                            const float * __restrict__ gate,
                                            float * __restrict__ out,
                                            float * __restrict__ split_buf,
                                            int seq_len, int split_stride, int n_splits) {
    __shared__ __align__(16) __half2 s_K[16][128];
    __shared__ __align__(16) __half2 s_V[16][128];

    const int hk       = blockIdx.x;
    const int split_id = blockIdx.y;
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq       = hk * 8 + warp_id;
    const int p_start  = split_id * split_stride;
    const int p_end    = (p_start + split_stride < seq_len) ? (p_start + split_stride) : seq_len;
    const float scale  = rsqrtf((float)Q4_HEAD_DIM);

    const float2 *q_ptr = (const float2 *)(q + hq * Q4_HEAD_DIM);
    float2 qv[4], acc[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        qv[i]  = q_ptr[lane + i * 32];
        acc[i] = make_float2(0.0f, 0.0f);
    }
    float m_run = -1.0e30f, l_run = 0.0f;

    for (int p0 = p_start; p0 < p_end; p0 += 16) {
        int n_p = (p_end - p0 < 16) ? (p_end - p0) : 16;
        load_kv_tile16<KV_INT8>(k_cache, v_cache, s_K, s_V, hk, p0, n_p, warp_id, lane);
        __syncthreads();

        int k = 0;
        for (; k + 3 < n_p; k += 4) {
            float ds[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 kv0 = __half22float2(s_K[k + j][lane +  0]);
                float2 kv1 = __half22float2(s_K[k + j][lane + 32]);
                float2 kv2 = __half22float2(s_K[k + j][lane + 64]);
                float2 kv3 = __half22float2(s_K[k + j][lane + 96]);
                ds[j] = fmaf(qv[0].x, kv0.x, fmaf(qv[0].y, kv0.y,
                        fmaf(qv[1].x, kv1.x, fmaf(qv[1].y, kv1.y,
                        fmaf(qv[2].x, kv2.x, fmaf(qv[2].y, kv2.y,
                        fmaf(qv[3].x, kv3.x, qv[3].y * kv3.y)))))));
            }
            float qsum = warp_reduce_sum_4(ds[0], ds[1], ds[2], ds[3], lane);
            float sc = (lane < 4) ? (qsum * scale) : -1.0e30f;
            float mt = fmaxf(sc, __shfl_xor_sync(0xFFFFFFFFU, sc, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFU, mt, 2));
            float mn = fmaxf(m_run, __shfl_sync(0xFFFFFFFFU, mt, 0));

            float eb = 0.0f;
            if (lane < 4)       eb = expf(sc - mn);
            else if (lane == 4) eb = expf(m_run - mn);
            float w0 = __shfl_sync(0xFFFFFFFFU, eb, 0);
            float w1 = __shfl_sync(0xFFFFFFFFU, eb, 1);
            float w2 = __shfl_sync(0xFFFFFFFFU, eb, 2);
            float w3 = __shfl_sync(0xFFFFFFFFU, eb, 3);
            float a  = __shfl_sync(0xFFFFFFFFU, eb, 4);
            m_run = mn;
            if (lane == 0) l_run = l_run * a + (w0 + w1 + w2 + w3);

            #pragma unroll
            for (int i = 0; i < 4; i++) { acc[i].x *= a; acc[i].y *= a; }
            float ws[4] = { w0, w1, w2, w3 };
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float w = ws[j];
                float2 vv0 = __half22float2(s_V[k + j][lane +  0]);
                float2 vv1 = __half22float2(s_V[k + j][lane + 32]);
                float2 vv2 = __half22float2(s_V[k + j][lane + 64]);
                float2 vv3 = __half22float2(s_V[k + j][lane + 96]);
                acc[0].x = fmaf(w, vv0.x, acc[0].x); acc[0].y = fmaf(w, vv0.y, acc[0].y);
                acc[1].x = fmaf(w, vv1.x, acc[1].x); acc[1].y = fmaf(w, vv1.y, acc[1].y);
                acc[2].x = fmaf(w, vv2.x, acc[2].x); acc[2].y = fmaf(w, vv2.y, acc[2].y);
                acc[3].x = fmaf(w, vv3.x, acc[3].x); acc[3].y = fmaf(w, vv3.y, acc[3].y);
            }
        }
        for (; k < n_p; k++) {
            float2 kv0 = __half22float2(s_K[k][lane +  0]);
            float2 kv1 = __half22float2(s_K[k][lane + 32]);
            float2 kv2 = __half22float2(s_K[k][lane + 64]);
            float2 kv3 = __half22float2(s_K[k][lane + 96]);

            float d = fmaf(qv[0].x, kv0.x, fmaf(qv[0].y, kv0.y,
                      fmaf(qv[1].x, kv1.x, fmaf(qv[1].y, kv1.y,
                      fmaf(qv[2].x, kv2.x, fmaf(qv[2].y, kv2.y,
                      fmaf(qv[3].x, kv3.x, qv[3].y * kv3.y)))))));
            float a, b;
            online_softmax_step_scalar(d, scale, lane, m_run, l_run, a, b);
            m_run = __shfl_sync(0xFFFFFFFFU, m_run, 0);

            float2 vv0 = __half22float2(s_V[k][lane +  0]);
            float2 vv1 = __half22float2(s_V[k][lane + 32]);
            float2 vv2 = __half22float2(s_V[k][lane + 64]);
            float2 vv3 = __half22float2(s_V[k][lane + 96]);
            acc[0].x = fmaf(b, vv0.x, acc[0].x * a); acc[0].y = fmaf(b, vv0.y, acc[0].y * a);
            acc[1].x = fmaf(b, vv1.x, acc[1].x * a); acc[1].y = fmaf(b, vv1.y, acc[1].y * a);
            acc[2].x = fmaf(b, vv2.x, acc[2].x * a); acc[2].y = fmaf(b, vv2.y, acc[2].y * a);
            acc[3].x = fmaf(b, vv3.x, acc[3].x * a); acc[3].y = fmaf(b, vv3.y, acc[3].y * a);
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv = 1.0f / __shfl_sync(0xFFFFFFFFU, l_run, 0);
        const float2 *g_ptr = (const float2 *)(gate + hq * Q4_HEAD_DIM);
        float2       *o_ptr = (float2 *)(out + hq * Q4_HEAD_DIM);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 g = g_ptr[lane + i * 32];
            o_ptr[lane + i * 32] = make_float2(acc[i].x * inv * dev_sigmoid(g.x),
                                               acc[i].y * inv * dev_sigmoid(g.y));
        }
    } else {
        if (lane == 0) {
            size_t ml_idx = ((size_t)(split_id * 3) * Q4_N_HEADS + hq) * 2;
            split_buf[ml_idx + 0] = m_run;
            split_buf[ml_idx + 1] = l_run;
        }
        const size_t base_acc = (size_t)Q4_KV_MAX_SPLITS * 3ULL * Q4_N_HEADS * 2ULL;
        float2 *acc_dst = (float2 *)(split_buf + base_acc + ((size_t)(split_id * 3) * Q4_N_HEADS + hq) * Q4_HEAD_DIM);
        #pragma unroll
        for (int i = 0; i < 4; i++) acc_dst[lane + i * 32] = acc[i];
    }
}

/* Split-K Group-Shared FlashDecoding (B=2, --mtp 1): 4-token QUAD softmax + 1x KV load for 16 queries! */
template <bool KV_INT8>
__global__ void gqa_decode_splitk_b2_kernel(const float * __restrict__ q_batch,
                                            const void * __restrict__ k_cache,
                                            const void * __restrict__ v_cache,
                                            const float * __restrict__ gate_batch,
                                            float * __restrict__ out_batch,
                                            float * __restrict__ split_buf,
                                            int pos0, int split_stride, int n_splits) {
    __shared__ __align__(16) __half2 s_K[16][128];
    __shared__ __align__(16) __half2 s_V[16][128];

    const int hk       = blockIdx.x;
    const int split_id = blockIdx.y;
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq       = hk * 8 + warp_id;
    const int max_seq  = pos0 + 2;
    const int p_start  = split_id * split_stride;
    const int p_end    = (p_start + split_stride < max_seq) ? (p_start + split_stride) : max_seq;
    const float scale  = rsqrtf((float)Q4_HEAD_DIM);

    const float2 *q0_ptr = (const float2 *)(q_batch + hq * Q4_HEAD_DIM);
    const float2 *q1_ptr = (const float2 *)(q_batch + 4096 + hq * Q4_HEAD_DIM);
    float2 q0[4], q1[4], acc0[4], acc1[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        q0[i]   = q0_ptr[lane + i * 32];
        q1[i]   = q1_ptr[lane + i * 32];
        acc0[i] = make_float2(0.0f, 0.0f);
        acc1[i] = make_float2(0.0f, 0.0f);
    }
    float m0 = -1.0e30f, l0 = 0.0f;
    float m1 = -1.0e30f, l1 = 0.0f;

    for (int p0 = p_start; p0 < p_end; p0 += 16) {
        int n_p = (p_end - p0 < 16) ? (p_end - p0) : 16;
        load_kv_tile16<KV_INT8>(k_cache, v_cache, s_K, s_V, hk, p0, n_p, warp_id, lane);
        __syncthreads();

        int k = 0;
        if (p0 + n_p - 1 <= pos0) {
            for (; k + 3 < n_p; k += 4) {
                float ds0[4], ds1[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    float2 kv0 = __half22float2(s_K[k + j][lane +  0]);
                    float2 kv1 = __half22float2(s_K[k + j][lane + 32]);
                    float2 kv2 = __half22float2(s_K[k + j][lane + 64]);
                    float2 kv3 = __half22float2(s_K[k + j][lane + 96]);
                    ds0[j] = fmaf(q0[0].x, kv0.x, fmaf(q0[0].y, kv0.y,
                             fmaf(q0[1].x, kv1.x, fmaf(q0[1].y, kv1.y,
                             fmaf(q0[2].x, kv2.x, fmaf(q0[2].y, kv2.y,
                             fmaf(q0[3].x, kv3.x, q0[3].y * kv3.y)))))));
                    ds1[j] = fmaf(q1[0].x, kv0.x, fmaf(q1[0].y, kv0.y,
                             fmaf(q1[1].x, kv1.x, fmaf(q1[1].y, kv1.y,
                             fmaf(q1[2].x, kv2.x, fmaf(q1[2].y, kv2.y,
                             fmaf(q1[3].x, kv3.x, q1[3].y * kv3.y)))))));
                }

                float qs0 = warp_reduce_sum_4(ds0[0], ds0[1], ds0[2], ds0[3], lane);
                float sc0 = (lane < 4) ? (qs0 * scale) : -1.0e30f;
                float mt0 = fmaxf(sc0, __shfl_xor_sync(0xFFFFFFFFU, sc0, 1));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFU, mt0, 2));
                float mn0 = fmaxf(m0, __shfl_sync(0xFFFFFFFFU, mt0, 0));
                float eb0 = (lane < 4) ? expf(sc0 - mn0) : ((lane == 4) ? expf(m0 - mn0) : 0.0f);
                float w00 = __shfl_sync(0xFFFFFFFFU, eb0, 0), w01 = __shfl_sync(0xFFFFFFFFU, eb0, 1);
                float w02 = __shfl_sync(0xFFFFFFFFU, eb0, 2), w03 = __shfl_sync(0xFFFFFFFFU, eb0, 3);
                float a0  = __shfl_sync(0xFFFFFFFFU, eb0, 4);
                m0 = mn0;
                if (lane == 0) l0 = l0 * a0 + (w00 + w01 + w02 + w03);

                float qs1 = warp_reduce_sum_4(ds1[0], ds1[1], ds1[2], ds1[3], lane);
                float sc1 = (lane < 4) ? (qs1 * scale) : -1.0e30f;
                float mt1 = fmaxf(sc1, __shfl_xor_sync(0xFFFFFFFFU, sc1, 1));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFU, mt1, 2));
                float mn1 = fmaxf(m1, __shfl_sync(0xFFFFFFFFU, mt1, 0));
                float eb1 = (lane < 4) ? expf(sc1 - mn1) : ((lane == 4) ? expf(m1 - mn1) : 0.0f);
                float w10 = __shfl_sync(0xFFFFFFFFU, eb1, 0), w11 = __shfl_sync(0xFFFFFFFFU, eb1, 1);
                float w12 = __shfl_sync(0xFFFFFFFFU, eb1, 2), w13 = __shfl_sync(0xFFFFFFFFU, eb1, 3);
                float a1  = __shfl_sync(0xFFFFFFFFU, eb1, 4);
                m1 = mn1;
                if (lane == 0) l1 = l1 * a1 + (w10 + w11 + w12 + w13);

                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    acc0[i].x *= a0; acc0[i].y *= a0;
                    acc1[i].x *= a1; acc1[i].y *= a1;
                }
                float ws0[4] = { w00, w01, w02, w03 };
                float ws1[4] = { w10, w11, w12, w13 };
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    float wa = ws0[j], wb = ws1[j];
                    float2 vv0 = __half22float2(s_V[k + j][lane +  0]);
                    float2 vv1 = __half22float2(s_V[k + j][lane + 32]);
                    float2 vv2 = __half22float2(s_V[k + j][lane + 64]);
                    float2 vv3 = __half22float2(s_V[k + j][lane + 96]);
                    acc0[0].x = fmaf(wa, vv0.x, acc0[0].x); acc0[0].y = fmaf(wa, vv0.y, acc0[0].y);
                    acc0[1].x = fmaf(wa, vv1.x, acc0[1].x); acc0[1].y = fmaf(wa, vv1.y, acc0[1].y);
                    acc0[2].x = fmaf(wa, vv2.x, acc0[2].x); acc0[2].y = fmaf(wa, vv2.y, acc0[2].y);
                    acc0[3].x = fmaf(wa, vv3.x, acc0[3].x); acc0[3].y = fmaf(wa, vv3.y, acc0[3].y);
                    acc1[0].x = fmaf(wb, vv0.x, acc1[0].x); acc1[0].y = fmaf(wb, vv0.y, acc1[0].y);
                    acc1[1].x = fmaf(wb, vv1.x, acc1[1].x); acc1[1].y = fmaf(wb, vv1.y, acc1[1].y);
                    acc1[2].x = fmaf(wb, vv2.x, acc1[2].x); acc1[2].y = fmaf(wb, vv2.y, acc1[2].y);
                    acc1[3].x = fmaf(wb, vv3.x, acc1[3].x); acc1[3].y = fmaf(wb, vv3.y, acc1[3].y);
                }
            }
        }
        for (; k < n_p; k++) {
            int p = p0 + k;
            bool act0 = (p <= pos0);
            bool act1 = (p <= pos0 + 1);
            float2 kv0 = __half22float2(s_K[k][lane +  0]);
            float2 kv1 = __half22float2(s_K[k][lane + 32]);
            float2 kv2 = __half22float2(s_K[k][lane + 64]);
            float2 kv3 = __half22float2(s_K[k][lane + 96]);

            float a0 = 1.0f, b0 = 0.0f, a1 = 1.0f, b1 = 0.0f;
            if (act0) {
                float d0 = fmaf(q0[0].x, kv0.x, fmaf(q0[0].y, kv0.y,
                           fmaf(q0[1].x, kv1.x, fmaf(q0[1].y, kv1.y,
                           fmaf(q0[2].x, kv2.x, fmaf(q0[2].y, kv2.y,
                           fmaf(q0[3].x, kv3.x, q0[3].y * kv3.y)))))));
                online_softmax_step_scalar(d0, scale, lane, m0, l0, a0, b0);
                m0 = __shfl_sync(0xFFFFFFFFU, m0, 0);
            }
            if (act1) {
                float d1 = fmaf(q1[0].x, kv0.x, fmaf(q1[0].y, kv0.y,
                           fmaf(q1[1].x, kv1.x, fmaf(q1[1].y, kv1.y,
                           fmaf(q1[2].x, kv2.x, fmaf(q1[2].y, kv2.y,
                           fmaf(q1[3].x, kv3.x, q1[3].y * kv3.y)))))));
                online_softmax_step_scalar(d1, scale, lane, m1, l1, a1, b1);
                m1 = __shfl_sync(0xFFFFFFFFU, m1, 0);
            }

            float2 vv0 = __half22float2(s_V[k][lane +  0]);
            float2 vv1 = __half22float2(s_V[k][lane + 32]);
            float2 vv2 = __half22float2(s_V[k][lane + 64]);
            float2 vv3 = __half22float2(s_V[k][lane + 96]);

            if (act0) {
                acc0[0].x = fmaf(b0, vv0.x, acc0[0].x * a0); acc0[0].y = fmaf(b0, vv0.y, acc0[0].y * a0);
                acc0[1].x = fmaf(b0, vv1.x, acc0[1].x * a0); acc0[1].y = fmaf(b0, vv1.y, acc0[1].y * a0);
                acc0[2].x = fmaf(b0, vv2.x, acc0[2].x * a0); acc0[2].y = fmaf(b0, vv2.y, acc0[2].y * a0);
                acc0[3].x = fmaf(b0, vv3.x, acc0[3].x * a0); acc0[3].y = fmaf(b0, vv3.y, acc0[3].y * a0);
            }
            if (act1) {
                acc1[0].x = fmaf(b1, vv0.x, acc1[0].x * a1); acc1[0].y = fmaf(b1, vv0.y, acc1[0].y * a1);
                acc1[1].x = fmaf(b1, vv1.x, acc1[1].x * a1); acc1[1].y = fmaf(b1, vv1.y, acc1[1].y * a1);
                acc1[2].x = fmaf(b1, vv2.x, acc1[2].x * a1); acc1[2].y = fmaf(b1, vv2.y, acc1[2].y * a1);
                acc1[3].x = fmaf(b1, vv3.x, acc1[3].x * a1); acc1[3].y = fmaf(b1, vv3.y, acc1[3].y * a1);
            }
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv0 = 1.0f / __shfl_sync(0xFFFFFFFFU, l0, 0);
        float inv1 = 1.0f / __shfl_sync(0xFFFFFFFFU, l1, 0);
        const float2 *g0 = (const float2 *)(gate_batch + hq * Q4_HEAD_DIM);
        const float2 *g1 = (const float2 *)(gate_batch + 4096 + hq * Q4_HEAD_DIM);
        float2 *o0 = (float2 *)(out_batch + hq * Q4_HEAD_DIM);
        float2 *o1 = (float2 *)(out_batch + 4096 + hq * Q4_HEAD_DIM);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 gv0 = g0[lane + i * 32], gv1 = g1[lane + i * 32];
            o0[lane + i * 32] = make_float2(acc0[i].x * inv0 * dev_sigmoid(gv0.x), acc0[i].y * inv0 * dev_sigmoid(gv0.y));
            o1[lane + i * 32] = make_float2(acc1[i].x * inv1 * dev_sigmoid(gv1.x), acc1[i].y * inv1 * dev_sigmoid(gv1.y));
        }
    } else {
        if (lane == 0) {
            size_t ml0 = ((size_t)(split_id * 3 + 0) * Q4_N_HEADS + hq) * 2;
            size_t ml1 = ((size_t)(split_id * 3 + 1) * Q4_N_HEADS + hq) * 2;
            split_buf[ml0 + 0] = m0; split_buf[ml0 + 1] = l0;
            split_buf[ml1 + 0] = m1; split_buf[ml1 + 1] = l1;
        }
        const size_t base_acc = (size_t)Q4_KV_MAX_SPLITS * 3ULL * Q4_N_HEADS * 2ULL;
        float2 *a0 = (float2 *)(split_buf + base_acc + ((size_t)(split_id * 3 + 0) * Q4_N_HEADS + hq) * Q4_HEAD_DIM);
        float2 *a1 = (float2 *)(split_buf + base_acc + ((size_t)(split_id * 3 + 1) * Q4_N_HEADS + hq) * Q4_HEAD_DIM);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            a0[lane + i * 32] = acc0[i];
            a1[lane + i * 32] = acc1[i];
        }
    }
}

/* Split-K Group-Shared FlashDecoding (B=3, --mtp 2): stages s_Q[3][8][128] in smem (40 KiB, 0 spills!) */
template <bool KV_INT8>
__global__ void gqa_decode_splitk_b3_kernel(const float * __restrict__ q_batch,
                                            const void * __restrict__ k_cache,
                                            const void * __restrict__ v_cache,
                                            const float * __restrict__ gate_batch,
                                            float * __restrict__ out_batch,
                                            float * __restrict__ split_buf,
                                            int pos0, int split_stride, int n_splits) {
    __shared__ __align__(16) float2  s_Q[3][8][128];
    __shared__ __align__(16) __half2 s_K[16][128];
    __shared__ __align__(16) __half2 s_V[16][128];

    const int hk       = blockIdx.x;
    const int split_id = blockIdx.y;
    const int warp_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int hq       = hk * 8 + warp_id;
    const int max_seq  = pos0 + 3;
    const int p_start  = split_id * split_stride;
    const int p_end    = (p_start + split_stride < max_seq) ? (p_start + split_stride) : max_seq;
    const float scale  = rsqrtf((float)Q4_HEAD_DIM);

    #pragma unroll
    for (int t = 0; t < 3; t++) {
        const float2 *qt = (const float2 *)(q_batch + (size_t)t * 4096 + hq * Q4_HEAD_DIM);
        #pragma unroll
        for (int i = 0; i < 4; i++) s_Q[t][warp_id][lane + i * 32] = qt[lane + i * 32];
    }

    float2 acc[3][4];
    float m_run[3] = { -1.0e30f, -1.0e30f, -1.0e30f };
    float l_run[3] = { 0.0f, 0.0f, 0.0f };
    #pragma unroll
    for (int t = 0; t < 3; t++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[t][i] = make_float2(0.0f, 0.0f);
    }

    for (int p0 = p_start; p0 < p_end; p0 += 16) {
        int n_p = (p_end - p0 < 16) ? (p_end - p0) : 16;
        load_kv_tile16<KV_INT8>(k_cache, v_cache, s_K, s_V, hk, p0, n_p, warp_id, lane);
        __syncthreads();

        for (int k = 0; k < n_p; k++) {
            int p = p0 + k;
            float2 kv0 = __half22float2(s_K[k][lane +  0]);
            float2 kv1 = __half22float2(s_K[k][lane + 32]);
            float2 kv2 = __half22float2(s_K[k][lane + 64]);
            float2 kv3 = __half22float2(s_K[k][lane + 96]);

            float2 vv0 = __half22float2(s_V[k][lane +  0]);
            float2 vv1 = __half22float2(s_V[k][lane + 32]);
            float2 vv2 = __half22float2(s_V[k][lane + 64]);
            float2 vv3 = __half22float2(s_V[k][lane + 96]);

            #pragma unroll
            for (int t = 0; t < 3; t++) {
                if (p <= pos0 + t) {
                    float2 q0 = s_Q[t][warp_id][lane +  0];
                    float2 q1 = s_Q[t][warp_id][lane + 32];
                    float2 q2 = s_Q[t][warp_id][lane + 64];
                    float2 q3 = s_Q[t][warp_id][lane + 96];
                    float d = fmaf(q0.x, kv0.x, fmaf(q0.y, kv0.y,
                              fmaf(q1.x, kv1.x, fmaf(q1.y, kv1.y,
                              fmaf(q2.x, kv2.x, fmaf(q2.y, kv2.y,
                              fmaf(q3.x, kv3.x, q3.y * kv3.y)))))));
                    float a, b;
                    online_softmax_step_scalar(d, scale, lane, m_run[t], l_run[t], a, b);
                    m_run[t] = __shfl_sync(0xFFFFFFFFU, m_run[t], 0);
                    acc[t][0].x = fmaf(b, vv0.x, acc[t][0].x * a); acc[t][0].y = fmaf(b, vv0.y, acc[t][0].y * a);
                    acc[t][1].x = fmaf(b, vv1.x, acc[t][1].x * a); acc[t][1].y = fmaf(b, vv1.y, acc[t][1].y * a);
                    acc[t][2].x = fmaf(b, vv2.x, acc[t][2].x * a); acc[t][2].y = fmaf(b, vv2.y, acc[t][2].y * a);
                    acc[t][3].x = fmaf(b, vv3.x, acc[t][3].x * a); acc[t][3].y = fmaf(b, vv3.y, acc[t][3].y * a);
                }
            }
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        #pragma unroll
        for (int t = 0; t < 3; t++) {
            float inv = 1.0f / __shfl_sync(0xFFFFFFFFU, l_run[t], 0);
            const float2 *gt = (const float2 *)(gate_batch + (size_t)t * 4096 + hq * Q4_HEAD_DIM);
            float2       *ot = (float2 *)(out_batch + (size_t)t * 4096 + hq * Q4_HEAD_DIM);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float2 gv = gt[lane + i * 32];
                ot[lane + i * 32] = make_float2(acc[t][i].x * inv * dev_sigmoid(gv.x),
                                                acc[t][i].y * inv * dev_sigmoid(gv.y));
            }
        }
    } else {
        const size_t base_acc = (size_t)Q4_KV_MAX_SPLITS * 3ULL * Q4_N_HEADS * 2ULL;
        #pragma unroll
        for (int t = 0; t < 3; t++) {
            if (lane == 0) {
                size_t ml = ((size_t)(split_id * 3 + t) * Q4_N_HEADS + hq) * 2;
                split_buf[ml + 0] = m_run[t];
                split_buf[ml + 1] = l_run[t];
            }
            float2 *ad = (float2 *)(split_buf + base_acc + ((size_t)(split_id * 3 + t) * Q4_N_HEADS + hq) * Q4_HEAD_DIM);
            #pragma unroll
            for (int i = 0; i < 4; i++) ad[lane + i * 32] = acc[t][i];
        }
    }
}

__global__ void gqa_splitk_reduce_kernel(const float * __restrict__ split_buf,
                                         const float * __restrict__ gate_batch,
                                         float * __restrict__ out_batch,
                                         int n_splits) {
    const int hq  = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ float sm_alpha[Q4_KV_MAX_SPLITS], sm_invL;
    if (tid < 32) {
        float m_s = -1.0e30f, l_s = 0.0f;
        if (tid < n_splits) {
            size_t ml_idx = ((size_t)(tid * 3 + tok) * Q4_N_HEADS + hq) * 2;
            m_s = split_buf[ml_idx + 0];
            l_s = split_buf[ml_idx + 1];
        }
        float m_max = __shfl_sync(0xFFFFFFFFU, warp_reduce_max(m_s), 0);
        float al    = (tid < n_splits && l_s > 0.0f) ? expf(m_s - m_max) : 0.0f;
        float w_s   = l_s * al;
        float sum_l = warp_reduce_sum(w_s);
        if (tid < Q4_KV_MAX_SPLITS) sm_alpha[tid] = al;
        if (tid == 0) sm_invL = (sum_l > 0.0f) ? (1.0f / sum_l) : 0.0f;
    }
    __syncthreads();

    const size_t base_acc = (size_t)Q4_KV_MAX_SPLITS * 3ULL * Q4_N_HEADS * 2ULL;
    float sum_v = 0.0f;
    for (int s = 0; s < n_splits; s++) {
        float al = sm_alpha[s];
        if (al > 0.0f) {
            size_t a_idx = base_acc + ((size_t)(s * 3 + tok) * Q4_N_HEADS + hq) * Q4_HEAD_DIM + tid;
            sum_v = fmaf(split_buf[a_idx], al, sum_v);
        }
    }
    size_t o_idx = (size_t)tok * 4096 + hq * Q4_HEAD_DIM + tid;
    out_batch[o_idx] = (sum_v * sm_invL) * dev_sigmoid(gate_batch[o_idx]);
}

static inline void compute_kv_split_params(int max_seq, const float *d_split_buf, int *out_stride, int *out_splits) {
    if (!d_split_buf || max_seq <= 128) {
        *out_stride = (max_seq > 0) ? max_seq : 1;
        *out_splits = 1;
        return;
    }
    int st = (max_seq + Q4_KV_MAX_SPLITS - 1) / Q4_KV_MAX_SPLITS;
    st = (st + 15) & ~15;
    if (st < 16) st = 16;
    int ns = (max_seq + st - 1) / st;
    if (ns < 1) ns = 1;
    if (ns > Q4_KV_MAX_SPLITS) ns = Q4_KV_MAX_SPLITS;
    *out_stride = st;
    *out_splits = ns;
}

extern "C" void q4_cuda_gqa_decode_gated(const float *d_q, const void *d_k_cache, const void *d_v_cache,
                                         uint16_t kv_type, const float *d_gate, float *d_out,
                                         float *d_split_buf, int seq_len, cudaStream_t stream) {
    int stride = 1, n_splits = 1;
    compute_kv_split_params(seq_len, d_split_buf, &stride, &n_splits);
    dim3 grid(Q4_N_KV_HEADS, n_splits);
    if (kv_type == Q4_TYPE_Q8_0) {
        gqa_decode_splitk_b1_kernel<true><<<grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, d_gate, d_out, d_split_buf, seq_len, stride, n_splits);
    } else {
        gqa_decode_splitk_b1_kernel<false><<<grid, 256, 0, stream>>>(
            d_q, d_k_cache, d_v_cache, d_gate, d_out, d_split_buf, seq_len, stride, n_splits);
    }
    if (n_splits > 1) {
        gqa_splitk_reduce_kernel<<<dim3(Q4_N_HEADS, 1), 256, 0, stream>>>(d_split_buf, d_gate, d_out, n_splits);
    }
}

/* ============================================================================
 * 7. MoE Router Top-8 + Shared Expert Gate + Fused Expert Gate/Up/SwiGLU & Down
 * ============================================================================ */

__global__ void router_top8_kernel(const float * __restrict__ logits,
                                   int32_t * __restrict__ top8_ids,
                                   float * __restrict__ top8_weights) {
    /* Single block, 256 threads (1 thread per expert e=0..255) */
    const int tid = threadIdx.x;
    float v = logits[tid];

    /* Softmax over all 256 experts */
    float mx = warp_reduce_max(v);
    __shared__ float smem[8], probs[256];
    if ((tid & 31) == 0) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? smem[tid] : -1.0e30f;
        t = warp_reduce_max(t);
        if (tid == 0) smem[0] = t;
    }
    __syncthreads();
    float gmax = smem[0];

    float ex = expf(v - gmax);
    float sm = warp_reduce_sum(ex);
    if ((tid & 31) == 0) smem[tid >> 5] = sm;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? smem[tid] : 0.0f;
        t = warp_reduce_sum(t);
        if (tid == 0) smem[0] = 1.0f / t;
    }
    __syncthreads();
    probs[tid] = ex * smem[0];
    __syncthreads();

    /* Thread 0 picks exact Top-8 in descending order + normalizes weights */
    if (tid == 0) {
        int32_t ids[8];
        float   ws[8];
        float   wsum = 0.0f;
        for (int k = 0; k < Q4_N_EXPERTS_USED; k++) {
            float best_p = -1.0f;
            int   best_e = 0;
            for (int e = 0; e < Q4_N_EXPERTS; e++) {
                if (probs[e] > best_p) {
                    best_p = probs[e];
                    best_e = e;
                }
            }
            ids[k] = best_e;
            ws[k]  = best_p;
            wsum  += best_p;
            probs[best_e] = -2.0f;
        }
        float denom = fmaxf(wsum, 6.103515625e-5f);
        for (int k = 0; k < Q4_N_EXPERTS_USED; k++) {
            top8_ids[k]     = ids[k];
            top8_weights[k] = ws[k] / denom;
        }
    }
}

extern "C" void q4_cuda_router_top8(const float *d_logits256, int32_t *d_top8_ids,
                                    float *d_top8_weights, cudaStream_t stream) {
    router_top8_kernel<<<1, 256, 0, stream>>>(d_logits256, d_top8_ids, d_top8_weights);
}

__global__ void shexp_gate_kernel(const float * __restrict__ w,
                                  const float * __restrict__ x,
                                  float * __restrict__ out_scalar) {
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) acc = fmaf(w[i], x[i], acc);
    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) out_scalar[0] = dev_sigmoid(v);
    }
}

extern "C" void q4_cuda_shexp_gate(const float *d_w, const float *d_x,
                                   float *d_gate_out, cudaStream_t stream) {
    shexp_gate_kernel<<<1, 256, 0, stream>>>(d_w, d_x, d_gate_out);
}

template <int WTYPE>
struct Iq3sGridSmem { uint32_t g[1]; };
template <>
struct Iq3sGridSmem<Q4_TYPE_IQ3_S> { uint32_t g[512]; };

template <int WTYPE, int N>
struct F32Smem { float v[N]; };
template <int N>
struct F32Smem<Q4_TYPE_IQ3_S, N> { float v[1]; };

/* Fused Expert Gate + Up + SwiGLU sharing d_x[2048] in 8 KiB shared memory */
template <int WTYPE>
__global__ void expert_gate_up_swiglu_kernel(const uint8_t * __restrict__ W_gate,
                                             const uint8_t * __restrict__ W_up,
                                             const float * __restrict__ x,
                                             float * __restrict__ mid,
                                             int d_ff, int d_in, size_t row_bytes) {
    __shared__ F32Smem<WTYPE, Q4_D_MODEL> s_x_buf;
    __shared__ Iq3sGridSmem<WTYPE> s_grid;
    if constexpr (WTYPE == Q4_TYPE_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            s_grid.g[i] = g_iq3s_grid[i];
        }
    } else {
        for (int i = threadIdx.x; i < d_in; i += blockDim.x) {
            s_x_buf.v[i] = x[i];
        }
    }
    __syncthreads();

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= d_ff) return;

    const float *s_x = s_x_buf.v;
    const uint8_t *rg = W_gate + (size_t)row * row_bytes;
    const uint8_t *ru = W_up   + (size_t)row * row_bytes;
    float vg = 0.0f, vu = 0.0f;

    if constexpr (WTYPE == Q4_TYPE_Q8_0) {
        vg = dot_row_q8_0(rg, s_x, d_in, lane);
        vu = dot_row_q8_0(ru, s_x, d_in, lane);
    } else if constexpr (WTYPE == Q4_TYPE_IQ3_S) {
        /* Read x via L1-cached float4 LDG (zero 8-way smem bank conflict!) + __shared__ s_grid! */
        vg = dot_row_iq3_s(rg, x, s_grid.g, d_in, lane);
        vu = dot_row_iq3_s(ru, x, s_grid.g, d_in, lane);
    } else if constexpr (WTYPE == Q4_TYPE_IQ4_XS) {
        vg = dot_row_iq4_xs(rg, s_x, d_in, lane);
        vu = dot_row_iq4_xs(ru, s_x, d_in, lane);
    } else if constexpr (WTYPE == Q4_TYPE_Q4_K) {
        vg = dot_row_q4_k(rg, s_x, d_in, lane);
        vu = dot_row_q4_k(ru, s_x, d_in, lane);
    } else if constexpr (WTYPE == Q4_TYPE_T3_2) {
        vg = dot_row_t3_2(rg, s_x, d_in, lane);
        vu = dot_row_t3_2(ru, s_x, d_in, lane);
    } else if constexpr (WTYPE == Q4_TYPE_P5_1) {
        vg = dot_row_p5_1(rg, s_x, d_in, lane);
        vu = dot_row_p5_1(ru, s_x, d_in, lane);
    } else if constexpr (WTYPE == Q4_TYPE_U27_1) {
        vg = dot_row_u27_1(rg, s_x, d_in, lane);
        vu = dot_row_u27_1(ru, s_x, d_in, lane);
    }

    if (lane == 0) {
        mid[row] = dev_silu(vg) * vu;
    }
}

extern "C" void q4_cuda_expert_gate_up_swiglu(const void *d_W_gate, const void *d_W_up, uint16_t w_type,
                                              const float *d_x, float *d_mid,
                                              int d_ff, int d_in, cudaStream_t stream) {
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(d_in / (int)bs) * (size_t)ts;
    int blocks = (d_ff + 3) / 4;
    const uint8_t *Wg = (const uint8_t *)d_W_gate;
    const uint8_t *Wu = (const uint8_t *)d_W_up;

    switch (w_type) {
        case Q4_TYPE_Q8_0:   expert_gate_up_swiglu_kernel<Q4_TYPE_Q8_0>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_IQ3_S:  expert_gate_up_swiglu_kernel<Q4_TYPE_IQ3_S> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_IQ4_XS: expert_gate_up_swiglu_kernel<Q4_TYPE_IQ4_XS><<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_Q4_K:   expert_gate_up_swiglu_kernel<Q4_TYPE_Q4_K>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_T3_2:   expert_gate_up_swiglu_kernel<Q4_TYPE_T3_2>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_P5_1:   expert_gate_up_swiglu_kernel<Q4_TYPE_P5_1>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_U27_1:  expert_gate_up_swiglu_kernel<Q4_TYPE_U27_1> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_ff, d_in, row_bytes); break;
        default: fprintf(stderr, "expert_gate_up_swiglu: unsupported type %u\n", w_type); break;
    }
}

/* Fused Expert Down + weighted accumulate sharing d_mid[512] in 2 KiB shared memory */
template <int WTYPE>
__global__ void expert_down_accum_kernel(const uint8_t * __restrict__ W_down,
                                         const float * __restrict__ mid,
                                         float * __restrict__ out,
                                         float host_scale,
                                         const float * __restrict__ dev_scale,
                                         int d_out, int d_ff, size_t row_bytes, int zero_first) {
    __shared__ float s_mid[Q4_D_FF_EXP];
    for (int i = threadIdx.x; i < d_ff; i += blockDim.x) {
        s_mid[i] = mid[i];
    }
    __syncthreads();

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= d_out) return;

    const uint8_t *rd = W_down + (size_t)row * row_bytes;
    float v = 0.0f;
    if      constexpr (WTYPE == Q4_TYPE_Q4_K)    v = dot_row_q4_k(rd, s_mid, d_ff, lane);
    else if constexpr (WTYPE == Q4_TYPE_Q4_K_P3) v = dot_row_q4_k_p3(rd, s_mid, d_ff, lane);
    else if constexpr (WTYPE == Q4_TYPE_Q4_K_P2) v = dot_row_q4_k_p2(rd, s_mid, d_ff, lane);
    else if constexpr (WTYPE == Q4_TYPE_Q8_0)    v = dot_row_q8_0(rd, s_mid, d_ff, lane);
    else if constexpr (WTYPE == Q4_TYPE_T3_2)    v = dot_row_t3_2(rd, s_mid, d_ff, lane);
    else if constexpr (WTYPE == Q4_TYPE_P5_1)    v = dot_row_p5_1(rd, s_mid, d_ff, lane);
    else if constexpr (WTYPE == Q4_TYPE_U27_1)   v = dot_row_u27_1(rd, s_mid, d_ff, lane);

    if (lane == 0) {
        float sc = dev_scale ? dev_scale[0] : host_scale;
        if (zero_first) out[row]  = v * sc;
        else            out[row] += v * sc;
    }
}

extern "C" void q4_cuda_expert_down_accum(const void *d_W_down, uint16_t w_type,
                                          const float *d_mid, float *d_out,
                                          float host_scale, const float *d_dev_scale,
                                          int d_out_dim, int d_ff, int zero_first,
                                          cudaStream_t stream) {
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(d_ff / (int)bs) * (size_t)ts;
    int blocks = (d_out_dim + 3) / 4;
    const uint8_t *Wd = (const uint8_t *)d_W_down;

    switch (w_type) {
        case Q4_TYPE_Q4_K:    expert_down_accum_kernel<Q4_TYPE_Q4_K>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, host_scale, d_dev_scale, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_Q4_K_P3: expert_down_accum_kernel<Q4_TYPE_Q4_K_P3><<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, host_scale, d_dev_scale, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_Q4_K_P2: expert_down_accum_kernel<Q4_TYPE_Q4_K_P2><<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, host_scale, d_dev_scale, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_Q8_0:    expert_down_accum_kernel<Q4_TYPE_Q8_0>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, host_scale, d_dev_scale, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_T3_2:    expert_down_accum_kernel<Q4_TYPE_T3_2>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, host_scale, d_dev_scale, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_P5_1:    expert_down_accum_kernel<Q4_TYPE_P5_1>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, host_scale, d_dev_scale, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_U27_1:   expert_down_accum_kernel<Q4_TYPE_U27_1>  <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, host_scale, d_dev_scale, d_out_dim, d_ff, row_bytes, zero_first); break;
        default: fprintf(stderr, "expert_down_accum: unsupported type %u\n", w_type); break;
    }
}

/* Fused B=2 Expert Gate+Up+SwiGLU: reads W_gate & W_up ONCE for 2 tokens! */
template <int WTYPE>
__global__ void expert_gate_up_swiglu_b2_kernel(const uint8_t * __restrict__ W_gate,
                                                const uint8_t * __restrict__ W_up,
                                                const float * __restrict__ x0,
                                                const float * __restrict__ x1,
                                                float * __restrict__ mid0,
                                                float * __restrict__ mid1,
                                                int d_ff, int d_in, size_t row_bytes) {
    __shared__ F32Smem<WTYPE, Q4_D_MODEL> s_x0_buf;
    __shared__ F32Smem<WTYPE, Q4_D_MODEL> s_x1_buf;
    __shared__ Iq3sGridSmem<WTYPE> s_grid;
    if constexpr (WTYPE == Q4_TYPE_IQ3_S) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) {
            s_grid.g[i] = g_iq3s_grid[i];
        }
    } else {
        for (int i = threadIdx.x; i < d_in; i += blockDim.x) {
            s_x0_buf.v[i] = x0[i];
            s_x1_buf.v[i] = x1[i];
        }
    }
    __syncthreads();

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= d_ff) return;

    const float *s_x0 = s_x0_buf.v;
    const float *s_x1 = s_x1_buf.v;
    const uint8_t *rg = W_gate + (size_t)row * row_bytes;
    const uint8_t *ru = W_up   + (size_t)row * row_bytes;
    float vg0 = 0.0f, vg1 = 0.0f, vu0 = 0.0f, vu1 = 0.0f;

    if constexpr (WTYPE == Q4_TYPE_Q8_0) {
        dot_row_q8_0_b2(rg, s_x0, s_x1, d_in, lane, &vg0, &vg1);
        dot_row_q8_0_b2(ru, s_x0, s_x1, d_in, lane, &vu0, &vu1);
    } else if constexpr (WTYPE == Q4_TYPE_IQ3_S) {
        dot_row_iq3_s_b2(rg, x0, x1, s_grid.g, d_in, lane, &vg0, &vg1);
        dot_row_iq3_s_b2(ru, x0, x1, s_grid.g, d_in, lane, &vu0, &vu1);
    } else if constexpr (WTYPE == Q4_TYPE_IQ4_XS) {
        dot_row_iq4_xs_b2(rg, s_x0, s_x1, d_in, lane, &vg0, &vg1);
        dot_row_iq4_xs_b2(ru, s_x0, s_x1, d_in, lane, &vu0, &vu1);
    } else if constexpr (WTYPE == Q4_TYPE_Q4_K) {
        dot_row_q4_k_b2(rg, s_x0, s_x1, d_in, lane, &vg0, &vg1);
        dot_row_q4_k_b2(ru, s_x0, s_x1, d_in, lane, &vu0, &vu1);
    } else if constexpr (WTYPE == Q4_TYPE_T3_2) {
        dot_row_t3_2_b2(rg, s_x0, s_x1, d_in, lane, &vg0, &vg1);
        dot_row_t3_2_b2(ru, s_x0, s_x1, d_in, lane, &vu0, &vu1);
    } else if constexpr (WTYPE == Q4_TYPE_P5_1) {
        dot_row_p5_1_b2(rg, s_x0, s_x1, d_in, lane, &vg0, &vg1);
        dot_row_p5_1_b2(ru, s_x0, s_x1, d_in, lane, &vu0, &vu1);
    } else if constexpr (WTYPE == Q4_TYPE_U27_1) {
        dot_row_u27_1_b2(rg, s_x0, s_x1, d_in, lane, &vg0, &vg1);
        dot_row_u27_1_b2(ru, s_x0, s_x1, d_in, lane, &vu0, &vu1);
    }

    if (lane == 0) {
        mid0[row] = dev_silu(vg0) * vu0;
        mid1[row] = dev_silu(vg1) * vu1;
    }
}

extern "C" void q4_cuda_expert_gate_up_swiglu_b2(const void *d_W_gate, const void *d_W_up, uint16_t w_type,
                                                 const float *d_x0, const float *d_x1,
                                                 float *d_mid0, float *d_mid1,
                                                 int d_ff, int d_in, cudaStream_t stream) {
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(d_in / (int)bs) * (size_t)ts;
    int blocks = (d_ff + 3) / 4;
    const uint8_t *Wg = (const uint8_t *)d_W_gate;
    const uint8_t *Wu = (const uint8_t *)d_W_up;

    switch (w_type) {
        case Q4_TYPE_Q8_0:   expert_gate_up_swiglu_b2_kernel<Q4_TYPE_Q8_0>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_mid0, d_mid1, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_IQ3_S:  expert_gate_up_swiglu_b2_kernel<Q4_TYPE_IQ3_S> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_mid0, d_mid1, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_IQ4_XS: expert_gate_up_swiglu_b2_kernel<Q4_TYPE_IQ4_XS><<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_mid0, d_mid1, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_Q4_K:   expert_gate_up_swiglu_b2_kernel<Q4_TYPE_Q4_K>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_mid0, d_mid1, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_T3_2:   expert_gate_up_swiglu_b2_kernel<Q4_TYPE_T3_2>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_mid0, d_mid1, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_P5_1:   expert_gate_up_swiglu_b2_kernel<Q4_TYPE_P5_1>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_mid0, d_mid1, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_U27_1:  expert_gate_up_swiglu_b2_kernel<Q4_TYPE_U27_1> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_mid0, d_mid1, d_ff, d_in, row_bytes); break;
        default:
            q4_cuda_expert_gate_up_swiglu(d_W_gate, d_W_up, w_type, d_x0, d_mid0, d_ff, d_in, stream);
            q4_cuda_expert_gate_up_swiglu(d_W_gate, d_W_up, w_type, d_x1, d_mid1, d_ff, d_in, stream);
            break;
    }
}

/* Fused B=2 Expert Down + Accum: reads W_down ONCE for 2 tokens! */
template <int WTYPE>
__global__ void expert_down_accum_b2_kernel(const uint8_t * __restrict__ W_down,
                                            const float * __restrict__ mid0,
                                            const float * __restrict__ mid1,
                                            float * __restrict__ out0,
                                            float * __restrict__ out1,
                                            float host_s0, float host_s1,
                                            const float * __restrict__ dev_s0,
                                            const float * __restrict__ dev_s1,
                                            int d_out, int d_ff, size_t row_bytes, int zero_first) {
    __shared__ float s_mid0[Q4_D_FF_EXP];
    __shared__ float s_mid1[Q4_D_FF_EXP];
    for (int i = threadIdx.x; i < d_ff; i += blockDim.x) {
        s_mid0[i] = mid0[i];
        s_mid1[i] = mid1[i];
    }
    __syncthreads();

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= d_out) return;

    const uint8_t *rd = W_down + (size_t)row * row_bytes;
    float v0 = 0.0f, v1 = 0.0f;
    if      constexpr (WTYPE == Q4_TYPE_Q4_K)    dot_row_q4_k_b2(rd, s_mid0, s_mid1, d_ff, lane, &v0, &v1);
    else if constexpr (WTYPE == Q4_TYPE_Q4_K_P3) dot_row_q4_k_p3_b2(rd, s_mid0, s_mid1, d_ff, lane, &v0, &v1);
    else if constexpr (WTYPE == Q4_TYPE_Q4_K_P2) dot_row_q4_k_p2_b2(rd, s_mid0, s_mid1, d_ff, lane, &v0, &v1);
    else if constexpr (WTYPE == Q4_TYPE_Q8_0)    dot_row_q8_0_b2(rd, s_mid0, s_mid1, d_ff, lane, &v0, &v1);
    else if constexpr (WTYPE == Q4_TYPE_T3_2)    dot_row_t3_2_b2(rd, s_mid0, s_mid1, d_ff, lane, &v0, &v1);
    else if constexpr (WTYPE == Q4_TYPE_P5_1)    dot_row_p5_1_b2(rd, s_mid0, s_mid1, d_ff, lane, &v0, &v1);
    else if constexpr (WTYPE == Q4_TYPE_U27_1)   dot_row_u27_1_b2(rd, s_mid0, s_mid1, d_ff, lane, &v0, &v1);

    if (lane == 0) {
        float sc0 = dev_s0 ? dev_s0[0] : host_s0;
        float sc1 = dev_s1 ? dev_s1[0] : host_s1;
        if (zero_first) {
            out0[row] = v0 * sc0;
            out1[row] = v1 * sc1;
        } else {
            out0[row] += v0 * sc0;
            out1[row] += v1 * sc1;
        }
    }
}

extern "C" void q4_cuda_expert_down_accum_b2(const void *d_W_down, uint16_t w_type,
                                             const float *d_mid0, const float *d_mid1,
                                             float *d_out0, float *d_out1,
                                             float host_s0, float host_s1,
                                             const float *d_dev_s0, const float *d_dev_s1,
                                             int d_out_dim, int d_ff, int zero_first,
                                             cudaStream_t stream) {
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(d_ff / (int)bs) * (size_t)ts;
    int blocks = (d_out_dim + 3) / 4;
    const uint8_t *Wd = (const uint8_t *)d_W_down;

    switch (w_type) {
        case Q4_TYPE_Q4_K:    expert_down_accum_b2_kernel<Q4_TYPE_Q4_K>   <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_out0, d_out1, host_s0, host_s1, d_dev_s0, d_dev_s1, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_Q4_K_P3: expert_down_accum_b2_kernel<Q4_TYPE_Q4_K_P3><<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_out0, d_out1, host_s0, host_s1, d_dev_s0, d_dev_s1, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_Q4_K_P2: expert_down_accum_b2_kernel<Q4_TYPE_Q4_K_P2><<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_out0, d_out1, host_s0, host_s1, d_dev_s0, d_dev_s1, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_Q8_0:    expert_down_accum_b2_kernel<Q4_TYPE_Q8_0>   <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_out0, d_out1, host_s0, host_s1, d_dev_s0, d_dev_s1, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_T3_2:    expert_down_accum_b2_kernel<Q4_TYPE_T3_2>   <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_out0, d_out1, host_s0, host_s1, d_dev_s0, d_dev_s1, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_P5_1:    expert_down_accum_b2_kernel<Q4_TYPE_P5_1>   <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_out0, d_out1, host_s0, host_s1, d_dev_s0, d_dev_s1, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_U27_1:   expert_down_accum_b2_kernel<Q4_TYPE_U27_1>  <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_out0, d_out1, host_s0, host_s1, d_dev_s0, d_dev_s1, d_out_dim, d_ff, row_bytes, zero_first); break;
        default:
            q4_cuda_expert_down_accum(d_W_down, w_type, d_mid0, d_out0, host_s0, d_dev_s0, d_out_dim, d_ff, zero_first, stream);
            q4_cuda_expert_down_accum(d_W_down, w_type, d_mid1, d_out1, host_s1, d_dev_s1, d_out_dim, d_ff, zero_first, stream);
            break;
    }
}

/* ============================================================================
 * 9. Fused B=3 Kernels (MTP --mtp 2) & Register-Resident Batched Prefill (B<=64)
 * ============================================================================ */

/* Per-warp 256-weight dequantizer into s_w[256] (32 lanes x 8 floats/lane -> 0 __syncthreads!) */
template <int WTYPE>
__device__ __forceinline__ void dequant_tile_256(const uint8_t *row_ptr, int blk_k, float *sw, int lane) {
    if constexpr (WTYPE == Q4_TYPE_Q8_0) {
        const int sub_b = lane >> 3; /* 0..3 */
        const int j     = lane & 7;  /* 0..7 */
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int b = blk_k * 8 + half * 4 + sub_b;
            const uint8_t *blk = row_ptr + (size_t)b * 34;
            float d = load_f16_u8(blk);
            const uint16_t *q16 = (const uint16_t *)(blk + 2 + (j << 2));
            uint32_t q4 = (uint32_t)q16[0] | ((uint32_t)q16[1] << 16);
            int dst = (half * 4 + sub_b) * 32 + (j << 2);
            sw[dst + 0] = d * (float)(int8_t)(q4);
            sw[dst + 1] = d * (float)(int8_t)(q4 >> 8);
            sw[dst + 2] = d * (float)(int8_t)(q4 >> 16);
            sw[dst + 3] = d * (float)(int8_t)(q4 >> 24);
        }
    } else if constexpr (WTYPE == Q4_TYPE_Q4_K) {
        const uint8_t *blk = row_ptr + (size_t)blk_k * 144;
        float d = load_f16_u8(blk + 0), dmin = load_f16_u8(blk + 2);
        const uint8_t *scales = blk + 4, *qs = blk + 16;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            dev_get_scale_min_k4(g * 2 + 0, scales, &sc1, &m1);
            dev_get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            uint8_t q = qs[g * 32 + lane];
            sw[g * 64 + lane]      = fmaf(d * (float)sc1, (float)(q & 0xF), -dmin * (float)m1);
            sw[g * 64 + lane + 32] = fmaf(d * (float)sc2, (float)(q >>  4), -dmin * (float)m2);
        }
    } else if constexpr (WTYPE == Q4_TYPE_Q4_K_P3) {
        const uint8_t *blk = row_ptr + (size_t)blk_k * 112;
        float d = load_f16_u8(blk + 0), dmin = load_f16_u8(blk + 2);
        const uint8_t *scales = blk + 4;
        uint8_t p2l = blk[16 + lane], p2h = blk[48 + lane], p1 = blk[80 + lane];
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            dev_get_scale_min_k4(g * 2 + 0, scales, &sc1, &m1);
            dev_get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            int q1 = (int)(((p2l >> (2 * g)) & 3U) << 2) | (int)(((p1 >> g)       & 1U) << 1);
            int q2 = (int)(((p2h >> (2 * g)) & 3U) << 2) | (int)(((p1 >> (4 + g)) & 1U) << 1);
            sw[g * 64 + lane]      = fmaf(d * (float)sc1, (float)q1 + 0.5f, -dmin * (float)m1);
            sw[g * 64 + lane + 32] = fmaf(d * (float)sc2, (float)q2 + 0.5f, -dmin * (float)m2);
        }
    } else if constexpr (WTYPE == Q4_TYPE_Q4_K_P2) {
        const uint8_t *blk = row_ptr + (size_t)blk_k * 80;
        float d = load_f16_u8(blk + 0), dmin = load_f16_u8(blk + 2);
        const uint8_t *scales = blk + 4;
        uint8_t p2l = blk[16 + lane], p2h = blk[48 + lane];
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            dev_get_scale_min_k4(g * 2 + 0, scales, &sc1, &m1);
            dev_get_scale_min_k4(g * 2 + 1, scales, &sc2, &m2);
            int q1 = (int)(((p2l >> (2 * g)) & 3U) << 2);
            int q2 = (int)(((p2h >> (2 * g)) & 3U) << 2);
            sw[g * 64 + lane]      = fmaf(d * (float)sc1, (float)q1 + 1.5f, -dmin * (float)m1);
            sw[g * 64 + lane + 32] = fmaf(d * (float)sc2, (float)q2 + 1.5f, -dmin * (float)m2);
        }
    } else if constexpr (WTYPE == Q4_TYPE_Q6_K) {
        const uint8_t *blk = row_ptr + (size_t)blk_k * 210;
        float d = load_f16_u8(blk + 208);
        const int h = lane >> 4, p = lane & 15, is = p >> 3;
        const uint16_t ql0w = *(const uint16_t *)(blk + h * 64 + 2 * p);
        const uint16_t ql1w = *(const uint16_t *)(blk + h * 64 + 32 + 2 * p);
        const uint16_t qhvw = *(const uint16_t *)(blk + 128 + h * 32 + 2 * p);
        const int8_t  *sc   = (const int8_t *)(blk + 192 + h * 8);
        float d0 = d * (float)sc[is + 0], d2 = d * (float)sc[is + 2];
        float d4 = d * (float)sc[is + 4], d6 = d * (float)sc[is + 6];
        uint32_t ql0a = ql0w & 0xFFU, ql0b = ql0w >> 8;
        uint32_t ql1a = ql1w & 0xFFU, ql1b = ql1w >> 8;
        uint32_t qha  = qhvw & 0xFFU, qhb  = qhvw >> 8;
        int dst = h * 128 + 2 * p;
        sw[dst +  0] = d0 * (float)((int)((ql0a & 0xFU) | (((qha >> 0) & 3U) << 4)) - 32);
        sw[dst +  1] = d0 * (float)((int)((ql0b & 0xFU) | (((qhb >> 0) & 3U) << 4)) - 32);
        sw[dst + 32] = d2 * (float)((int)((ql1a & 0xFU) | (((qha >> 2) & 3U) << 4)) - 32);
        sw[dst + 33] = d2 * (float)((int)((ql1b & 0xFU) | (((qhb >> 2) & 3U) << 4)) - 32);
        sw[dst + 64] = d4 * (float)((int)((ql0a >>  4)  | (((qha >> 4) & 3U) << 4)) - 32);
        sw[dst + 65] = d4 * (float)((int)((ql0b >>  4)  | (((qhb >> 4) & 3U) << 4)) - 32);
        sw[dst + 96] = d6 * (float)((int)((ql1a >>  4)  | (((qha >> 6) & 3U) << 4)) - 32);
        sw[dst + 97] = d6 * (float)((int)((ql1b >>  4)  | (((qhb >> 6) & 3U) << 4)) - 32);
    } else if constexpr (WTYPE == Q4_TYPE_IQ4_XS) {
        const uint8_t *blk = row_ptr + (size_t)blk_k * 136;
        float d = load_f16_u8(blk + 0);
        uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        const uint8_t *scales_l = blk + 4, *qs = blk + 8;
        const int j = lane & 15, sub = lane >> 4;
        const int lut = iq4nl_lut_init(lane);
        #pragma unroll
        for (int half = 0; half < 4; half++) {
            int ib = half * 2 + sub;
            int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            uint8_t q = qs[ib * 16 + j];
            sw[ib * 32 + j]      = dl * iq4nl_shfl(lut, q & 0xF);
            sw[ib * 32 + j + 16] = dl * iq4nl_shfl(lut, q >>  4);
        }
    } else if constexpr (WTYPE == Q4_TYPE_IQ3_S) {
        const uint8_t *blk = row_ptr + (size_t)blk_k * 110;
        float d = load_f16_u8(blk + 0);
        const int ib = lane >> 2, l = lane & 3;
        uint8_t sc_byte = blk[106 + (ib >> 1)];
        int sc_nib = (ib & 1) ? (sc_byte >> 4) : (sc_byte & 0xF);
        float db = d * (float)(1 + 2 * sc_nib);
        uint8_t qh_b = blk[66 + ib];
        uint8_t q0 = blk[2 + ib * 8 + 2 * l], q1 = blk[2 + ib * 8 + 2 * l + 1];
        uint8_t sgn = blk[74 + ib * 4 + l];
        uint32_t g1 = __ldg(&g_iq3s_grid[(uint32_t)q0 | (((uint32_t)qh_b << (8 - 2 * l)) & 256U)]);
        uint32_t g2 = __ldg(&g_iq3s_grid[(uint32_t)q1 | (((uint32_t)qh_b << (7 - 2 * l)) & 256U)]);
        int dst = lane << 3;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float v1 = (float)((g1 >> (8 * j)) & 0xFFU);
            float v2 = (float)((g2 >> (8 * j)) & 0xFFU);
            if (sgn & (1U << j))       v1 = -v1;
            if (sgn & (1U << (j + 4))) v2 = -v2;
            sw[dst + j]     = db * v1;
            sw[dst + 4 + j] = db * v2;
        }
    } else if constexpr (WTYPE == Q4_TYPE_BF16) {
        const uint16_t *w = (const uint16_t *)row_ptr + (size_t)blk_k * 256;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int k = lane + i * 32;
            sw[k] = __uint_as_float(((uint32_t)w[k]) << 16);
        }
    } else if constexpr (WTYPE == Q4_TYPE_F16) {
        const __half *w = (const __half *)row_ptr + (size_t)blk_k * 256;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int k = lane + i * 32;
            sw[k] = __half2float(w[k]);
        }
    } else if constexpr (WTYPE == Q4_TYPE_F32) {
        const float *w = (const float *)row_ptr + (size_t)blk_k * 256;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int k = lane + i * 32;
            sw[k] = w[k];
        }
    } else if constexpr (WTYPE == Q4_TYPE_IQ4_NL) {
        const int j = lane & 15, hi = lane >> 4;
        #pragma unroll
        for (int sb = 0; sb < 8; sb++) {
            const uint8_t *blk = row_ptr + (size_t)(blk_k * 8 + sb) * 18;
            float d = load_f16_u8(blk);
            uint8_t q = blk[2 + j];
            sw[sb * 32 + lane] = d * (float)c_kvalues_iq4nl[hi ? (q >> 4) : (q & 0xF)];
        }
    } else if constexpr (WTYPE == Q4_TYPE_T3_2) {
        __shared__ uint32_t s_blk[4][28];
        uint32_t *sb32 = s_blk[threadIdx.x >> 5];
        const uint8_t *sby = (const uint8_t *)sb32;
        const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)(blk_k >> 1) * 108);
        if (lane < 27) sb32[lane] = blk32[lane];
        __syncwarp();
        uint32_t wk = sb32[0];
        const TritByteInfo ti = trit_byte_init(lane);
        const int add_t = (lane < 30) ? 8 : 2;
        const int s_str = (lane < 30) ? 24 : 2;
        const int t0 = ti.o0 + add_t, t1 = ti.o1 + add_t, t2 = ti.o2 + add_t, t3 = ti.o3 + add_t;
        const int s_base = (blk_k & 1) << 1;
        #pragma unroll
        for (int sb = 0; sb < 2; sb++) {
            int s = s_base + sb;
            float d = c_t3_2_grid[(wk >> (s << 3)) & 0xFFu];
            const int sd = s * s_str;
            const int dst = sb * 128 + lane;
            sw[dst +  0] = d * (float)(trit_u8(sby[t0 + sd], ti.pw_even) - 1);
            sw[dst + 32] = d * (float)(trit_u8(sby[t1 + sd], ti.pw_odd)  - 1);
            sw[dst + 64] = d * (float)(trit_u8(sby[t2 + sd], ti.pw_even) - 1);
            sw[dst + 96] = d * (float)(trit_u8(sby[t3 + sd], ti.pw_odd)  - 1);
        }
    } else if constexpr (WTYPE == Q4_TYPE_P5_1) {
        #pragma unroll
        for (int sb = 0; sb < 2; sb++) {
            const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)(blk_k * 2 + sb) * 40);
            uint32_t w  = (lane < 10) ? blk32[lane] : 0u;
            uint32_t w8 = __shfl_sync(0xFFFFFFFFu, w, 8);
            uint32_t w9 = __shfl_sync(0xFFFFFFFFu, w, 9);
            float d     = __half2float(__ushort_as_half((uint16_t)(w9 >> 16)));
            uint64_t h48 = (uint64_t)w8 | ((uint64_t)(w9 & 0xFFFFu) << 32);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                sw[sb * 128 + (c << 5) + lane] = d * (float)p5_from_warp(w, h48, c, lane);
            }
        }
    } else if constexpr (WTYPE == Q4_TYPE_U27_1) {
        __shared__ uint32_t s_blk[4][20];
        uint32_t *sb32 = s_blk[threadIdx.x >> 5];
        const uint8_t *sby = (const uint8_t *)sb32;
        const TritByteInfo ti = trit_byte_init(lane);
        const int oB0 = ti.o0 + ti.deltaB, oB1 = ti.o1 + ti.deltaB, oB2 = ti.o2 + ti.deltaB, oB3 = ti.o3 + ti.deltaB;
        #pragma unroll
        for (int sb = 0; sb < 2; sb++) {
            const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)(blk_k * 2 + sb) * 80);
            if (lane < 20) sb32[lane] = blk32[lane];
            __syncwarp();
            float d = __half2float(__ushort_as_half((uint16_t)(sb32[0] & 0xFFFFu)));
            const int dst = sb * 128 + lane;
            sw[dst +  0] = d * (float)(9 * trit_u8(sby[ti.o0], ti.pw_even) + 3 * trit_u8(sby[oB0], ti.pw_even) + trit_u8(sby[ti.o0 + 52], ti.pw_even) - 13);
            sw[dst + 32] = d * (float)(9 * trit_u8(sby[ti.o1], ti.pw_odd)  + 3 * trit_u8(sby[oB1], ti.pw_odd)  + trit_u8(sby[ti.o1 + 52], ti.pw_odd)  - 13);
            sw[dst + 64] = d * (float)(9 * trit_u8(sby[ti.o2], ti.pw_even) + 3 * trit_u8(sby[oB2], ti.pw_even) + trit_u8(sby[ti.o2 + 52], ti.pw_even) - 13);
            sw[dst + 96] = d * (float)(9 * trit_u8(sby[ti.o3], ti.pw_odd)  + 3 * trit_u8(sby[oB3], ti.pw_odd)  + trit_u8(sby[ti.o3 + 52], ti.pw_odd)  - 13);
            __syncwarp();
        }
    } else if constexpr (WTYPE == Q4_TYPE_U81_1) {
        __shared__ uint32_t s_blk[4][28];
        uint32_t *sb32 = s_blk[threadIdx.x >> 5];
        const uint8_t *sby = (const uint8_t *)sb32;
        const TritByteInfo ti = trit_byte_init(lane);
        const int oB0 = ti.o0 + ti.deltaB, oB1 = ti.o1 + ti.deltaB, oB2 = ti.o2 + ti.deltaB, oB3 = ti.o3 + ti.deltaB;
        #pragma unroll
        for (int sb = 0; sb < 2; sb++) {
            const uint32_t *blk32 = (const uint32_t *)(row_ptr + (size_t)(blk_k * 2 + sb) * 108);
            if (lane < 27) sb32[lane] = blk32[lane];
            __syncwarp();
            float d = __half2float(__ushort_as_half((uint16_t)(sb32[0] & 0xFFFFu)));
            const int dst = sb * 128 + lane;
            sw[dst +  0] = d * (float)(27 * trit_u8(sby[ti.o0], ti.pw_even) + 9 * trit_u8(sby[oB0], ti.pw_even) + 3 * trit_u8(sby[ti.o0 + 52], ti.pw_even) + trit_u8(sby[oB0 + 52], ti.pw_even) - 40);
            sw[dst + 32] = d * (float)(27 * trit_u8(sby[ti.o1], ti.pw_odd)  + 9 * trit_u8(sby[oB1], ti.pw_odd)  + 3 * trit_u8(sby[ti.o1 + 52], ti.pw_odd)  + trit_u8(sby[oB1 + 52], ti.pw_odd)  - 40);
            sw[dst + 64] = d * (float)(27 * trit_u8(sby[ti.o2], ti.pw_even) + 9 * trit_u8(sby[oB2], ti.pw_even) + 3 * trit_u8(sby[ti.o2 + 52], ti.pw_even) + trit_u8(sby[oB2 + 52], ti.pw_even) - 40);
            sw[dst + 96] = d * (float)(27 * trit_u8(sby[ti.o3], ti.pw_odd)  + 9 * trit_u8(sby[oB3], ti.pw_odd)  + 3 * trit_u8(sby[ti.o3 + 52], ti.pw_odd)  + trit_u8(sby[oB3 + 52], ti.pw_odd)  - 40);
            __syncwarp();
        }
    }
    __syncwarp();
}

/* ============================================================================
 * Native Ampere sm_87 Tensor Core WMMA Batched Prefill GEMM (FP16 x FP16 -> FP32)
 * ZERO cuBLAS, ZERO external libs, ZERO extra DRAM! Dequantizes W on-the-fly in smem!
 * ============================================================================ */

template <int WTYPE>
__global__ void gemm_batch_wmma_32x32_kernel(const uint8_t * __restrict__ W,
                                             const float * __restrict__ X,
                                             float * __restrict__ Y,
                                             int M, int K, int x_stride, int B, size_t row_bytes, float scale) {
    __shared__ __align__(16) __half s_W[32][264];
    __shared__ __align__(16) __half s_X[32][264];
    __shared__ __align__(16) float  s_tmp[4][256];

    const int warp_id = threadIdx.x >> 5; /* 0..3 */
    const int lane    = threadIdx.x & 31;
    const int wm      = warp_id >> 1;     /* 0..1 (rows 0..15 / 16..31) */
    const int wn      = warp_id & 1;      /* 0..1 (toks 0..15 / 16..31) */
    const int m0      = blockIdx.x * 32;
    const int n_tiles = K >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    float *tmp = s_tmp[warp_id];
    const __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));

    for (int b = 0; b < n_tiles; b++) {
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < M) {
                dequant_tile_256<WTYPE>(W + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        const size_t k_off = (size_t)b * 256;
        for (int t = warp_id; t < 32; t += 4) {
            __half2 *dst2 = (__half2 *)s_X[t];
            if (t < B) {
                const float2 *x2 = (const float2 *)(X + (size_t)t * x_stride + k_off);
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(x2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        __syncthreads();

        if (wn * 16 < B) {
            #pragma unroll
            for (int kk = 0; kk < 256; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
                wmma::load_matrix_sync(frag_a, &s_X[wn * 16][kk], 264);
                wmma::load_matrix_sync(frag_b, &s_W[wm * 16][kk], 264);
                wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
            }
        }
        __syncthreads();
    }

    if (wn * 16 < B) {
        float *s_C = (float *)s_W + warp_id * 256;
        wmma::store_matrix_sync(s_C, frag_c, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int ti = wn * 16 + (idx >> 4);
            int ri = m0 + wm * 16 + (idx & 15);
            if (ti < B && ri < M) Y[(size_t)ti * M + ri] = s_C[idx] * scale;
        }
    }
}

template <int WTYPE>
__global__ void gemm_batch_wmma_32x64_kernel(const uint8_t * __restrict__ W,
                                             const float * __restrict__ X,
                                             float * __restrict__ Y,
                                             int M, int K, int x_stride, int B, size_t row_bytes, float scale) {
    __shared__ __align__(16) __half s_W[32][264];
    __shared__ __align__(16) __half s_X[64][136];
    __shared__ __align__(16) float  s_tmp[4][256];

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int wm      = warp_id >> 1; /* 0..1 (rows 0..15 / 16..31) */
    const int wn      = warp_id & 1;  /* 0..1 (toks 0..31 / 32..63) */
    const int m0      = blockIdx.x * 32;
    const int t0      = blockIdx.y * 64;
    const int n_tiles = K >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c0, frag_c1;
    wmma::fill_fragment(frag_c0, 0.0f);
    wmma::fill_fragment(frag_c1, 0.0f);

    float *tmp = s_tmp[warp_id];
    const __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    const bool has_t0 = (t0 + wn * 32 < B);
    const bool has_t1 = (t0 + wn * 32 + 16 < B);

    for (int b = 0; b < n_tiles; b++) {
        /* Dequantize 32 rows x 256 cols ONCE for up to 64 tokens! */
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < M) {
                dequant_tile_256<WTYPE>(W + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const size_t k_off = (size_t)b * 256 + (size_t)h * 128;
            for (int t = warp_id; t < 64; t += 4) {
                __half2 *dst2 = (__half2 *)s_X[t];
                int gt = t0 + t;
                if (gt < B) {
                    const float2 *x2 = (const float2 *)(X + (size_t)gt * x_stride + k_off);
                    dst2[lane]      = __float22half2_rn(x2[lane]);
                    dst2[lane + 32] = __float22half2_rn(x2[lane + 32]);
                } else {
                    dst2[lane]      = z2;
                    dst2[lane + 32] = z2;
                }
            }
            __syncthreads();

            if (has_t0) {
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
                    wmma::load_matrix_sync(frag_b, &s_W[wm * 16][h * 128 + kk], 264);
                    wmma::load_matrix_sync(frag_a, &s_X[wn * 32][kk], 136);
                    wmma::mma_sync(frag_c0, frag_a, frag_b, frag_c0);
                    if (has_t1) {
                        wmma::load_matrix_sync(frag_a, &s_X[wn * 32 + 16][kk], 136);
                        wmma::mma_sync(frag_c1, frag_a, frag_b, frag_c1);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (has_t0) {
        float *s_C = (float *)s_W + warp_id * 256;
        wmma::store_matrix_sync(s_C, frag_c0, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int ti = t0 + wn * 32 + (idx >> 4);
            int ri = m0 + wm * 16 + (idx & 15);
            if (ti < B && ri < M) Y[(size_t)ti * M + ri] = s_C[idx] * scale;
        }
        if (has_t1) {
            __syncwarp();
            wmma::store_matrix_sync(s_C, frag_c1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                int ti = t0 + wn * 32 + 16 + (idx >> 4);
                int ri = m0 + wm * 16 + (idx & 15);
                if (ti < B && ri < M) Y[(size_t)ti * M + ri] = s_C[idx] * scale;
            }
        }
    }
}

/* Wide 32x128 WMMA Prefill GEMM: dequantizes W ONCE per 128 tokens (2x fewer W dequants!) */
template <int WTYPE>
__global__ void gemm_batch_wmma_32x128_kernel(const uint8_t * __restrict__ W,
                                              const float * __restrict__ X,
                                              float * __restrict__ Y,
                                              int M, int K, int x_stride, int B, size_t row_bytes, float scale) {
    __shared__ __align__(16) __half s_W[32][264];
    __shared__ __align__(16) __half s_X[64][136];
    __shared__ __align__(16) float  s_tmp[4][256];

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int wm      = warp_id >> 1; /* 0..1 (rows 0..15 / 16..31) */
    const int wn      = warp_id & 1;  /* 0..1 (toks 0..31 / 32..63 within each 64-tok half) */
    const int m0      = blockIdx.x * 32;
    const int t0      = blockIdx.y * 128;
    const int n_tiles = K >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1, fc2, fc3;
    wmma::fill_fragment(fc0, 0.0f);
    wmma::fill_fragment(fc1, 0.0f);
    wmma::fill_fragment(fc2, 0.0f);
    wmma::fill_fragment(fc3, 0.0f);

    float *tmp = s_tmp[warp_id];
    const __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    const bool has_t0 = (t0 + wn * 32 < B);
    const bool has_t1 = (t0 + wn * 32 + 16 < B);
    const bool has_h1 = (t0 + 64 < B);
    const bool has_t2 = (t0 + 64 + wn * 32 < B);
    const bool has_t3 = (t0 + 64 + wn * 32 + 16 < B);

    for (int b = 0; b < n_tiles; b++) {
        /* Dequantize 32 rows x 256 cols ONCE for ALL 128 tokens! */
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < M) {
                dequant_tile_256<WTYPE>(W + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        /* Token half 0: t0 + 0..63 */
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const size_t k_off = (size_t)b * 256 + (size_t)h * 128;
            for (int t = warp_id; t < 64; t += 4) {
                __half2 *dst2 = (__half2 *)s_X[t];
                int gt = t0 + t;
                if (gt < B) {
                    const float2 *x2 = (const float2 *)(X + (size_t)gt * x_stride + k_off);
                    dst2[lane]      = __float22half2_rn(x2[lane]);
                    dst2[lane + 32] = __float22half2_rn(x2[lane + 32]);
                } else {
                    dst2[lane]      = z2;
                    dst2[lane + 32] = z2;
                }
            }
            __syncthreads();
            if (has_t0) {
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &s_W[wm * 16][h * 128 + kk], 264);
                    wmma::load_matrix_sync(fa, &s_X[wn * 32][kk], 136);
                    wmma::mma_sync(fc0, fa, fb, fc0);
                    if (has_t1) {
                        wmma::load_matrix_sync(fa, &s_X[wn * 32 + 16][kk], 136);
                        wmma::mma_sync(fc1, fa, fb, fc1);
                    }
                }
            }
            __syncthreads();
        }
        /* Token half 1: t0 + 64..127 (reuses s_W already in shared memory!) */
        if (has_h1) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const size_t k_off = (size_t)b * 256 + (size_t)h * 128;
                for (int t = warp_id; t < 64; t += 4) {
                    __half2 *dst2 = (__half2 *)s_X[t];
                    int gt = t0 + 64 + t;
                    if (gt < B) {
                        const float2 *x2 = (const float2 *)(X + (size_t)gt * x_stride + k_off);
                        dst2[lane]      = __float22half2_rn(x2[lane]);
                        dst2[lane + 32] = __float22half2_rn(x2[lane + 32]);
                    } else {
                        dst2[lane]      = z2;
                        dst2[lane + 32] = z2;
                    }
                }
                __syncthreads();
                if (has_t2) {
                    #pragma unroll
                    for (int kk = 0; kk < 128; kk += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                        wmma::load_matrix_sync(fb, &s_W[wm * 16][h * 128 + kk], 264);
                        wmma::load_matrix_sync(fa, &s_X[wn * 32][kk], 136);
                        wmma::mma_sync(fc2, fa, fb, fc2);
                        if (has_t3) {
                            wmma::load_matrix_sync(fa, &s_X[wn * 32 + 16][kk], 136);
                            wmma::mma_sync(fc3, fa, fb, fc3);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    float *s_C = (float *)s_W + warp_id * 256;
    if (has_t0) {
        wmma::store_matrix_sync(s_C, fc0, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int ti = t0 + wn * 32 + (idx >> 4);
            int ri = m0 + wm * 16 + (idx & 15);
            if (ti < B && ri < M) Y[(size_t)ti * M + ri] = s_C[idx] * scale;
        }
        if (has_t1) {
            __syncwarp();
            wmma::store_matrix_sync(s_C, fc1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                int ti = t0 + wn * 32 + 16 + (idx >> 4);
                int ri = m0 + wm * 16 + (idx & 15);
                if (ti < B && ri < M) Y[(size_t)ti * M + ri] = s_C[idx] * scale;
            }
        }
    }
    if (has_t2) {
        __syncwarp();
        wmma::store_matrix_sync(s_C, fc2, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int ti = t0 + 64 + wn * 32 + (idx >> 4);
            int ri = m0 + wm * 16 + (idx & 15);
            if (ti < B && ri < M) Y[(size_t)ti * M + ri] = s_C[idx] * scale;
        }
        if (has_t3) {
            __syncwarp();
            wmma::store_matrix_sync(s_C, fc3, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                int ti = t0 + 64 + wn * 32 + 16 + (idx >> 4);
                int ri = m0 + wm * 16 + (idx & 15);
                if (ti < B && ri < M) Y[(size_t)ti * M + ri] = s_C[idx] * scale;
            }
        }
    }
}

extern "C" void q4_cuda_gemm_batch_xstride(const void *d_W, uint16_t w_type, const float *d_X, int x_stride,
                                           float *d_Y, int M, int K, int B, float scale, cudaStream_t stream) {
    if (B <= 0) return;
    if (B == 1) { q4_cuda_gemv(d_W, w_type, d_X, d_Y, M, K, scale, stream); return; }
    if (B == 2) { q4_cuda_gemv_b2(d_W, w_type, d_X, d_X + x_stride, d_Y, d_Y + M, M, K, scale, stream); return; }
    if (B == 3) {
        q4_cuda_gemv_b3(d_W, w_type, d_X, d_X + x_stride, d_X + 2 * x_stride,
                        d_Y, d_Y + M, d_Y + 2 * M, M, K, scale, stream);
        return;
    }
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(K / (int)bs) * (size_t)ts;
    int blocks_x = (M + 31) / 32;
    const uint8_t *W = (const uint8_t *)d_W;

    if (B > 64) {
        dim3 grid(blocks_x, (B + 127) / 128);
        switch (w_type) {
            case Q4_TYPE_Q8_0:   gemm_batch_wmma_32x128_kernel<Q4_TYPE_Q8_0>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_Q4_K:   gemm_batch_wmma_32x128_kernel<Q4_TYPE_Q4_K>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_Q6_K:   gemm_batch_wmma_32x128_kernel<Q4_TYPE_Q6_K>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_IQ4_XS: gemm_batch_wmma_32x128_kernel<Q4_TYPE_IQ4_XS><<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_IQ3_S:  gemm_batch_wmma_32x128_kernel<Q4_TYPE_IQ3_S> <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_IQ4_NL: gemm_batch_wmma_32x128_kernel<Q4_TYPE_IQ4_NL><<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_BF16:   gemm_batch_wmma_32x128_kernel<Q4_TYPE_BF16>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_F16:    gemm_batch_wmma_32x128_kernel<Q4_TYPE_F16>   <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_F32:    gemm_batch_wmma_32x128_kernel<Q4_TYPE_F32>   <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_T3_2:   gemm_batch_wmma_32x128_kernel<Q4_TYPE_T3_2>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_P5_1:   gemm_batch_wmma_32x128_kernel<Q4_TYPE_P5_1>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_U27_1:  gemm_batch_wmma_32x128_kernel<Q4_TYPE_U27_1> <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_U81_1:  gemm_batch_wmma_32x128_kernel<Q4_TYPE_U81_1> <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            default: fprintf(stderr, "q4_cuda_gemm_batch: unsupported type %u\n", w_type); break;
        }
    } else if (B > 32) {
        dim3 grid(blocks_x, (B + 63) / 64);
        switch (w_type) {
            case Q4_TYPE_Q8_0:   gemm_batch_wmma_32x64_kernel<Q4_TYPE_Q8_0>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_Q4_K:   gemm_batch_wmma_32x64_kernel<Q4_TYPE_Q4_K>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_Q6_K:   gemm_batch_wmma_32x64_kernel<Q4_TYPE_Q6_K>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_IQ4_XS: gemm_batch_wmma_32x64_kernel<Q4_TYPE_IQ4_XS><<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_IQ3_S:  gemm_batch_wmma_32x64_kernel<Q4_TYPE_IQ3_S> <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_IQ4_NL: gemm_batch_wmma_32x64_kernel<Q4_TYPE_IQ4_NL><<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_BF16:   gemm_batch_wmma_32x64_kernel<Q4_TYPE_BF16>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_F16:    gemm_batch_wmma_32x64_kernel<Q4_TYPE_F16>   <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_F32:    gemm_batch_wmma_32x64_kernel<Q4_TYPE_F32>   <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_T3_2:   gemm_batch_wmma_32x64_kernel<Q4_TYPE_T3_2>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_P5_1:   gemm_batch_wmma_32x64_kernel<Q4_TYPE_P5_1>  <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_U27_1:  gemm_batch_wmma_32x64_kernel<Q4_TYPE_U27_1> <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_U81_1:  gemm_batch_wmma_32x64_kernel<Q4_TYPE_U81_1> <<<grid, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            default: fprintf(stderr, "q4_cuda_gemm_batch: unsupported type %u\n", w_type); break;
        }
    } else {
        switch (w_type) {
            case Q4_TYPE_Q8_0:   gemm_batch_wmma_32x32_kernel<Q4_TYPE_Q8_0>  <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_Q4_K:   gemm_batch_wmma_32x32_kernel<Q4_TYPE_Q4_K>  <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_Q6_K:   gemm_batch_wmma_32x32_kernel<Q4_TYPE_Q6_K>  <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_IQ4_XS: gemm_batch_wmma_32x32_kernel<Q4_TYPE_IQ4_XS><<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_IQ3_S:  gemm_batch_wmma_32x32_kernel<Q4_TYPE_IQ3_S> <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_IQ4_NL: gemm_batch_wmma_32x32_kernel<Q4_TYPE_IQ4_NL><<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_BF16:   gemm_batch_wmma_32x32_kernel<Q4_TYPE_BF16>  <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_F16:    gemm_batch_wmma_32x32_kernel<Q4_TYPE_F16>   <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_F32:    gemm_batch_wmma_32x32_kernel<Q4_TYPE_F32>   <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_T3_2:   gemm_batch_wmma_32x32_kernel<Q4_TYPE_T3_2>  <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_P5_1:   gemm_batch_wmma_32x32_kernel<Q4_TYPE_P5_1>  <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_U27_1:  gemm_batch_wmma_32x32_kernel<Q4_TYPE_U27_1> <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            case Q4_TYPE_U81_1:  gemm_batch_wmma_32x32_kernel<Q4_TYPE_U81_1> <<<blocks_x, 128, 0, stream>>>(W, d_X, d_Y, M, K, x_stride, B, row_bytes, scale); break;
            default: fprintf(stderr, "q4_cuda_gemm_batch: unsupported type %u\n", w_type); break;
        }
    }
}

extern "C" void q4_cuda_gemm_batch(const void *d_W, uint16_t w_type, const float *d_X, float *d_Y,
                                   int M, int K, int B, float scale, cudaStream_t stream) {
    q4_cuda_gemm_batch_xstride(d_W, w_type, d_X, K, d_Y, M, K, B, scale, stream);
}

/* Fused B=3 GEMV (reads W ONCE in registers for 3 tokens — hot decode path for --mtp 2!) */
template <int WTYPE>
__global__ void gemv_warp_b3_kernel(const uint8_t * __restrict__ W,
                                    const float * __restrict__ x0,
                                    const float * __restrict__ x1,
                                    const float * __restrict__ x2,
                                    float * __restrict__ y0,
                                    float * __restrict__ y1,
                                    float * __restrict__ y2,
                                    int M, int K, size_t row_bytes, float scale) {
    __shared__ float s_W[4][256];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const uint8_t *rp = W + (size_t)row * row_bytes;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;

    if constexpr (WTYPE == Q4_TYPE_Q8_0) {
        const int nb = K >> 5, sub_b = lane >> 3, j = lane & 7;
        for (int b = sub_b; b < nb; b += 4) {
            const uint8_t *blk = rp + (size_t)b * 34;
            float d = load_f16_u8(blk);
            const uint16_t *q16 = (const uint16_t *)(blk + 2 + (j << 2));
            uint32_t q4 = (uint32_t)q16[0] | ((uint32_t)q16[1] << 16);
            int off = (b << 5) + (j << 2);
            float q0 = (float)(int8_t)(q4), q1 = (float)(int8_t)(q4 >> 8);
            float q2 = (float)(int8_t)(q4 >> 16), q3 = (float)(int8_t)(q4 >> 24);
            float4 v0 = *(const float4 *)(x0 + off);
            float4 v1 = *(const float4 *)(x1 + off);
            float4 v2 = *(const float4 *)(x2 + off);
            s0 = fmaf(d, fmaf(q0, v0.x, fmaf(q1, v0.y, fmaf(q2, v0.z, q3 * v0.w))), s0);
            s1 = fmaf(d, fmaf(q0, v1.x, fmaf(q1, v1.y, fmaf(q2, v1.z, q3 * v1.w))), s1);
            s2 = fmaf(d, fmaf(q0, v2.x, fmaf(q1, v2.y, fmaf(q2, v2.z, q3 * v2.w))), s2);
        }
    } else {
        float *sw = s_W[warp_id];
        const int n_tiles = K >> 8;
        for (int b = 0; b < n_tiles; b++) {
            dequant_tile_256<WTYPE>(rp, b, sw, lane);
            const float4 *w4 = (const float4 *)sw;
            float4 a0 = w4[lane], a1 = w4[lane + 32];
            size_t k_off = (size_t)b * 256;
            float4 u0 = ((const float4 *)(x0 + k_off))[lane], u1 = ((const float4 *)(x0 + k_off))[lane + 32];
            float4 v0 = ((const float4 *)(x1 + k_off))[lane], v1 = ((const float4 *)(x1 + k_off))[lane + 32];
            float4 z0 = ((const float4 *)(x2 + k_off))[lane], z1 = ((const float4 *)(x2 + k_off))[lane + 32];
            s0 += fmaf(a0.x, u0.x, fmaf(a0.y, u0.y, fmaf(a0.z, u0.z, a0.w * u0.w)))
                + fmaf(a1.x, u1.x, fmaf(a1.y, u1.y, fmaf(a1.z, u1.z, a1.w * u1.w)));
            s1 += fmaf(a0.x, v0.x, fmaf(a0.y, v0.y, fmaf(a0.z, v0.z, a0.w * v0.w)))
                + fmaf(a1.x, v1.x, fmaf(a1.y, v1.y, fmaf(a1.z, v1.z, a1.w * v1.w)));
            s2 += fmaf(a0.x, z0.x, fmaf(a0.y, z0.y, fmaf(a0.z, z0.z, a0.w * z0.w)))
                + fmaf(a1.x, z1.x, fmaf(a1.y, z1.y, fmaf(a1.z, z1.z, a1.w * z1.w)));
        }
    }
    s0 = warp_reduce_sum(s0);
    s1 = warp_reduce_sum(s1);
    s2 = warp_reduce_sum(s2);
    if (lane == 0) {
        y0[row] = s0 * scale;
        y1[row] = s1 * scale;
        y2[row] = s2 * scale;
    }
}

extern "C" void q4_cuda_gemv_b3(const void *d_W, uint16_t w_type,
                                const float *d_x0, const float *d_x1, const float *d_x2,
                                float *d_y0, float *d_y1, float *d_y2,
                                int M, int K, float scale, cudaStream_t stream) {
    if (w_type == Q4_TYPE_Q6_K && K == Q4_D_MODEL) {
        q4_cuda_gemv_q6k_b3(d_W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, scale, stream);
        return;
    }
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(K / (int)bs) * (size_t)ts;
    int blocks = (M + 3) / 4;
    const uint8_t *W = (const uint8_t *)d_W;
    switch (w_type) {
        case Q4_TYPE_Q8_0:  gemv_warp_b3_kernel<Q4_TYPE_Q8_0> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale); break;
        case Q4_TYPE_Q4_K:  gemv_warp_b3_kernel<Q4_TYPE_Q4_K> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale); break;
        case Q4_TYPE_BF16:  gemv_warp_b3_kernel<Q4_TYPE_BF16> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale); break;
        case Q4_TYPE_F16:   gemv_warp_b3_kernel<Q4_TYPE_F16>  <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale); break;
        case Q4_TYPE_F32:   gemv_warp_b3_kernel<Q4_TYPE_F32>  <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale); break;
        case Q4_TYPE_T3_2:  gemv_warp_b3_kernel<Q4_TYPE_T3_2> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale); break;
        case Q4_TYPE_P5_1:  gemv_warp_b3_kernel<Q4_TYPE_P5_1> <<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale); break;
        case Q4_TYPE_U27_1: gemv_warp_b3_kernel<Q4_TYPE_U27_1><<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale); break;
        case Q4_TYPE_U81_1: gemv_warp_b3_kernel<Q4_TYPE_U81_1><<<blocks, 128, 0, stream>>>(W, d_x0, d_x1, d_x2, d_y0, d_y1, d_y2, M, K, row_bytes, scale); break;
        default:
            q4_cuda_gemv_b2(d_W, w_type, d_x0, d_x1, d_y0, d_y1, M, K, scale, stream);
            q4_cuda_gemv   (d_W, w_type, d_x2, d_y2, M, K, scale, stream);
            break;
    }
}

/* Fused B=3 Expert Gate+Up+SwiGLU & Down+Accum (reads expert ONCE for 3 tokens!) */
template <int WTYPE>
__global__ void expert_gate_up_swiglu_b3_kernel(const uint8_t * __restrict__ W_gate,
                                                const uint8_t * __restrict__ W_up,
                                                const float * __restrict__ x0,
                                                const float * __restrict__ x1,
                                                const float * __restrict__ x2,
                                                float * __restrict__ mid0,
                                                float * __restrict__ mid1,
                                                float * __restrict__ mid2,
                                                int d_ff, int d_in, size_t row_bytes) {
    __shared__ float s_W[4][256];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= d_ff) return;

    float *sw = s_W[warp_id];
    const int n_tiles = d_in >> 8;
    const uint8_t *rg = W_gate + (size_t)row * row_bytes;
    const uint8_t *ru = W_up   + (size_t)row * row_bytes;
    float vg0 = 0.0f, vg1 = 0.0f, vg2 = 0.0f;
    float vu0 = 0.0f, vu1 = 0.0f, vu2 = 0.0f;

    for (int b = 0; b < n_tiles; b++) {
        size_t k_off = (size_t)b * 256;
        float4 u0 = ((const float4 *)(x0 + k_off))[lane], u1 = ((const float4 *)(x0 + k_off))[lane + 32];
        float4 v0 = ((const float4 *)(x1 + k_off))[lane], v1 = ((const float4 *)(x1 + k_off))[lane + 32];
        float4 z0 = ((const float4 *)(x2 + k_off))[lane], z1 = ((const float4 *)(x2 + k_off))[lane + 32];

        dequant_tile_256<WTYPE>(rg, b, sw, lane);
        const float4 *w4 = (const float4 *)sw;
        float4 a0 = w4[lane], a1 = w4[lane + 32];
        vg0 += fmaf(a0.x, u0.x, fmaf(a0.y, u0.y, fmaf(a0.z, u0.z, a0.w * u0.w))) + fmaf(a1.x, u1.x, fmaf(a1.y, u1.y, fmaf(a1.z, u1.z, a1.w * u1.w)));
        vg1 += fmaf(a0.x, v0.x, fmaf(a0.y, v0.y, fmaf(a0.z, v0.z, a0.w * v0.w))) + fmaf(a1.x, v1.x, fmaf(a1.y, v1.y, fmaf(a1.z, v1.z, a1.w * v1.w)));
        vg2 += fmaf(a0.x, z0.x, fmaf(a0.y, z0.y, fmaf(a0.z, z0.z, a0.w * z0.w))) + fmaf(a1.x, z1.x, fmaf(a1.y, z1.y, fmaf(a1.z, z1.z, a1.w * z1.w)));

        dequant_tile_256<WTYPE>(ru, b, sw, lane);
        a0 = w4[lane]; a1 = w4[lane + 32];
        vu0 += fmaf(a0.x, u0.x, fmaf(a0.y, u0.y, fmaf(a0.z, u0.z, a0.w * u0.w))) + fmaf(a1.x, u1.x, fmaf(a1.y, u1.y, fmaf(a1.z, u1.z, a1.w * u1.w)));
        vu1 += fmaf(a0.x, v0.x, fmaf(a0.y, v0.y, fmaf(a0.z, v0.z, a0.w * v0.w))) + fmaf(a1.x, v1.x, fmaf(a1.y, v1.y, fmaf(a1.z, v1.z, a1.w * v1.w)));
        vu2 += fmaf(a0.x, z0.x, fmaf(a0.y, z0.y, fmaf(a0.z, z0.z, a0.w * z0.w))) + fmaf(a1.x, z1.x, fmaf(a1.y, z1.y, fmaf(a1.z, z1.z, a1.w * z1.w)));
    }
    vg0 = warp_reduce_sum(vg0); vg1 = warp_reduce_sum(vg1); vg2 = warp_reduce_sum(vg2);
    vu0 = warp_reduce_sum(vu0); vu1 = warp_reduce_sum(vu1); vu2 = warp_reduce_sum(vu2);
    if (lane == 0) {
        mid0[row] = dev_silu(vg0) * vu0;
        mid1[row] = dev_silu(vg1) * vu1;
        mid2[row] = dev_silu(vg2) * vu2;
    }
}

extern "C" void q4_cuda_expert_gate_up_swiglu_b3(const void *d_W_gate, const void *d_W_up, uint16_t w_type,
                                                 const float *d_x0, const float *d_x1, const float *d_x2,
                                                 float *d_mid0, float *d_mid1, float *d_mid2,
                                                 int d_ff, int d_in, cudaStream_t stream) {
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(d_in / (int)bs) * (size_t)ts;
    int blocks = (d_ff + 3) / 4;
    const uint8_t *Wg = (const uint8_t *)d_W_gate, *Wu = (const uint8_t *)d_W_up;
    switch (w_type) {
        case Q4_TYPE_Q8_0:   expert_gate_up_swiglu_b3_kernel<Q4_TYPE_Q8_0>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_x2, d_mid0, d_mid1, d_mid2, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_IQ3_S:  expert_gate_up_swiglu_b3_kernel<Q4_TYPE_IQ3_S> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_x2, d_mid0, d_mid1, d_mid2, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_IQ4_XS: expert_gate_up_swiglu_b3_kernel<Q4_TYPE_IQ4_XS><<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_x2, d_mid0, d_mid1, d_mid2, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_Q4_K:   expert_gate_up_swiglu_b3_kernel<Q4_TYPE_Q4_K>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_x2, d_mid0, d_mid1, d_mid2, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_T3_2:   expert_gate_up_swiglu_b3_kernel<Q4_TYPE_T3_2>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_x2, d_mid0, d_mid1, d_mid2, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_P5_1:   expert_gate_up_swiglu_b3_kernel<Q4_TYPE_P5_1>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_x2, d_mid0, d_mid1, d_mid2, d_ff, d_in, row_bytes); break;
        case Q4_TYPE_U27_1:  expert_gate_up_swiglu_b3_kernel<Q4_TYPE_U27_1> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x0, d_x1, d_x2, d_mid0, d_mid1, d_mid2, d_ff, d_in, row_bytes); break;
        default:
            q4_cuda_expert_gate_up_swiglu_b2(d_W_gate, d_W_up, w_type, d_x0, d_x1, d_mid0, d_mid1, d_ff, d_in, stream);
            q4_cuda_expert_gate_up_swiglu   (d_W_gate, d_W_up, w_type, d_x2, d_mid2, d_ff, d_in, stream);
            break;
    }
}

template <int WTYPE>
__global__ void expert_down_accum_b3_kernel(const uint8_t * __restrict__ W_down,
                                            const float * __restrict__ mid0,
                                            const float * __restrict__ mid1,
                                            const float * __restrict__ mid2,
                                            float * __restrict__ out0,
                                            float * __restrict__ out1,
                                            float * __restrict__ out2,
                                            float host_s0, float host_s1, float host_s2,
                                            const float * __restrict__ dev_s0,
                                            const float * __restrict__ dev_s1,
                                            const float * __restrict__ dev_s2,
                                            int d_out, int d_ff, size_t row_bytes, int zero_first) {
    __shared__ float s_W[4][256];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= d_out) return;

    float *sw = s_W[warp_id];
    const int n_tiles = d_ff >> 8;
    const uint8_t *rd = W_down + (size_t)row * row_bytes;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;

    for (int b = 0; b < n_tiles; b++) {
        dequant_tile_256<WTYPE>(rd, b, sw, lane);
        const float4 *w4 = (const float4 *)sw;
        float4 a0 = w4[lane], a1 = w4[lane + 32];
        size_t k_off = (size_t)b * 256;
        float4 u0 = ((const float4 *)(mid0 + k_off))[lane], u1 = ((const float4 *)(mid0 + k_off))[lane + 32];
        float4 v0 = ((const float4 *)(mid1 + k_off))[lane], v1 = ((const float4 *)(mid1 + k_off))[lane + 32];
        float4 z0 = ((const float4 *)(mid2 + k_off))[lane], z1 = ((const float4 *)(mid2 + k_off))[lane + 32];
        s0 += fmaf(a0.x, u0.x, fmaf(a0.y, u0.y, fmaf(a0.z, u0.z, a0.w * u0.w))) + fmaf(a1.x, u1.x, fmaf(a1.y, u1.y, fmaf(a1.z, u1.z, a1.w * u1.w)));
        s1 += fmaf(a0.x, v0.x, fmaf(a0.y, v0.y, fmaf(a0.z, v0.z, a0.w * v0.w))) + fmaf(a1.x, v1.x, fmaf(a1.y, v1.y, fmaf(a1.z, v1.z, a1.w * v1.w)));
        s2 += fmaf(a0.x, z0.x, fmaf(a0.y, z0.y, fmaf(a0.z, z0.z, a0.w * z0.w))) + fmaf(a1.x, z1.x, fmaf(a1.y, z1.y, fmaf(a1.z, z1.z, a1.w * z1.w)));
    }
    s0 = warp_reduce_sum(s0); s1 = warp_reduce_sum(s1); s2 = warp_reduce_sum(s2);
    if (lane == 0) {
        float sc0 = dev_s0 ? dev_s0[0] : host_s0;
        float sc1 = dev_s1 ? dev_s1[0] : host_s1;
        float sc2 = dev_s2 ? dev_s2[0] : host_s2;
        if (zero_first) { out0[row]  = s0 * sc0; out1[row]  = s1 * sc1; out2[row]  = s2 * sc2; }
        else            { out0[row] += s0 * sc0; out1[row] += s1 * sc1; out2[row] += s2 * sc2; }
    }
}

extern "C" void q4_cuda_expert_down_accum_b3(const void *d_W_down, uint16_t w_type,
                                             const float *d_mid0, const float *d_mid1, const float *d_mid2,
                                             float *d_out0, float *d_out1, float *d_out2,
                                             float host_s0, float host_s1, float host_s2,
                                             const float *d_dev_s0, const float *d_dev_s1, const float *d_dev_s2,
                                             int d_out_dim, int d_ff, int zero_first,
                                             cudaStream_t stream) {
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(w_type, &bs, &ts);
    size_t row_bytes = (size_t)(d_ff / (int)bs) * (size_t)ts;
    int blocks = (d_out_dim + 3) / 4;
    const uint8_t *Wd = (const uint8_t *)d_W_down;
    switch (w_type) {
        case Q4_TYPE_Q4_K:    expert_down_accum_b3_kernel<Q4_TYPE_Q4_K>   <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_mid2, d_out0, d_out1, d_out2, host_s0, host_s1, host_s2, d_dev_s0, d_dev_s1, d_dev_s2, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_Q4_K_P3: expert_down_accum_b3_kernel<Q4_TYPE_Q4_K_P3><<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_mid2, d_out0, d_out1, d_out2, host_s0, host_s1, host_s2, d_dev_s0, d_dev_s1, d_dev_s2, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_Q4_K_P2: expert_down_accum_b3_kernel<Q4_TYPE_Q4_K_P2><<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_mid2, d_out0, d_out1, d_out2, host_s0, host_s1, host_s2, d_dev_s0, d_dev_s1, d_dev_s2, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_Q8_0:    expert_down_accum_b3_kernel<Q4_TYPE_Q8_0>   <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_mid2, d_out0, d_out1, d_out2, host_s0, host_s1, host_s2, d_dev_s0, d_dev_s1, d_dev_s2, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_T3_2:    expert_down_accum_b3_kernel<Q4_TYPE_T3_2>   <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_mid2, d_out0, d_out1, d_out2, host_s0, host_s1, host_s2, d_dev_s0, d_dev_s1, d_dev_s2, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_P5_1:    expert_down_accum_b3_kernel<Q4_TYPE_P5_1>   <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_mid2, d_out0, d_out1, d_out2, host_s0, host_s1, host_s2, d_dev_s0, d_dev_s1, d_dev_s2, d_out_dim, d_ff, row_bytes, zero_first); break;
        case Q4_TYPE_U27_1:   expert_down_accum_b3_kernel<Q4_TYPE_U27_1>  <<<blocks, 128, 0, stream>>>(Wd, d_mid0, d_mid1, d_mid2, d_out0, d_out1, d_out2, host_s0, host_s1, host_s2, d_dev_s0, d_dev_s1, d_dev_s2, d_out_dim, d_ff, row_bytes, zero_first); break;
        default:
            q4_cuda_expert_down_accum_b2(d_W_down, w_type, d_mid0, d_mid1, d_out0, d_out1, host_s0, host_s1, d_dev_s0, d_dev_s1, d_out_dim, d_ff, zero_first, stream);
            q4_cuda_expert_down_accum   (d_W_down, w_type, d_mid2, d_out2, host_s2, d_dev_s2, d_out_dim, d_ff, zero_first, stream);
            break;
    }
}

/* Native Ampere sm_87 Tensor Core WMMA Expert Gate+Up+SwiGLU & Expert Down
 * Three specialized tiles for 100% warp occupancy across every MoE token fanout:
 *   m <= 16      : 16x16 Split-K=2 (parallel W_gate+W_up, 32 blocks, 0 idle warps, ~29 KiB smem)
 *   16 < m <= 32 : 32x32 (16 blocks, 4 active warps)
 *   32 < m <= 64 : 32x64 (16 blocks, 4 active warps x 2 token tiles) */
template <int WTYPE>
__global__ void expert_gu_swiglu_wmma_16x16_kernel(const uint8_t * __restrict__ W_gate,
                                                   const uint8_t * __restrict__ W_up,
                                                   const float * __restrict__ X,
                                                   float * __restrict__ mid_out,
                                                   const int32_t * __restrict__ tok_idx,
                                                   int m, int d_ff, int d_in, size_t row_bytes) {
    __shared__ __align__(16) __half s_Wg[16][264];
    __shared__ __align__(16) __half s_Wu[16][264];
    __shared__ __align__(16) __half s_X[16][264];
    __shared__ __align__(16) float  s_tmp[4][256];

    const int warp_id = threadIdx.x >> 5; /* 0..3 */
    const int lane    = threadIdx.x & 31;
    const int is_up   = warp_id >> 1;     /* 0 = W_gate, 1 = W_up */
    const int wk      = warp_id & 1;      /* 0 = kk 0..127, 1 = kk 128..255 */
    const int m0      = blockIdx.x * 16;
    const int n_tiles = d_in >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    float *tmp = s_tmp[warp_id];
    const __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    const uint8_t *W_src = is_up ? W_up : W_gate;
    __half (*s_Wdst)[264] = is_up ? s_Wu : s_Wg;

    /* Zero padded rows j >= m ONCE before the K-loop */
    for (int j = warp_id; j < 16; j += 4) {
        if (j >= m) {
            __half2 *dst2 = (__half2 *)s_X[j];
            #pragma unroll
            for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
        }
    }

    for (int b = 0; b < n_tiles; b++) {
        const size_t k_off = (size_t)b * 256;
        for (int j = warp_id; j < m; j += 4) {
            __half2 *dst2 = (__half2 *)s_X[j];
            int t = tok_idx ? tok_idx[j] : j;
            const float2 *x2 = (const float2 *)(X + (size_t)t * d_in + k_off);
            #pragma unroll
            for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(x2[lane + i * 32]);
        }
        /* Warps 0,1 dequant W_gate[16x256] IN PARALLEL with Warps 2,3 dequantizing W_up[16x256] */
        for (int r = wk; r < 16; r += 2) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_Wdst[r];
            if (row < d_ff) {
                dequant_tile_256<WTYPE>(W_src + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        __syncthreads();

        const int k0 = wk * 128;
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
            wmma::load_matrix_sync(frag_a, &s_X[0][k0 + kk], 264);
            wmma::load_matrix_sync(frag_b, &s_Wdst[0][k0 + kk], 264);
            wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        }
        __syncthreads();
    }

    float *s_C = (float *)s_Wg;
    wmma::store_matrix_sync(s_C + warp_id * 256, frag_c, 16, wmma::mem_row_major);
    __syncthreads();
    for (int idx = threadIdx.x; idx < 256; idx += 128) {
        int j  = idx >> 4;
        int ri = m0 + (idx & 15);
        if (j < m && ri < d_ff) {
            float g = s_C[0 * 256 + idx] + s_C[1 * 256 + idx];
            float u = s_C[2 * 256 + idx] + s_C[3 * 256 + idx];
            mid_out[(size_t)j * d_ff + ri] = dev_silu(g) * u;
        }
    }
}

template <int WTYPE>
__global__ void expert_gu_swiglu_wmma_32x32_kernel(const uint8_t * __restrict__ W_gate,
                                                   const uint8_t * __restrict__ W_up,
                                                   const float * __restrict__ X,
                                                   float * __restrict__ mid_out,
                                                   const int32_t * __restrict__ tok_idx,
                                                   int m, int d_ff, int d_in, size_t row_bytes) {
    __shared__ __align__(16) __half s_W[32][264];
    __shared__ __align__(16) __half s_X[32][264];
    __shared__ __align__(16) float  s_tmp[4][256];

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int wm      = warp_id >> 1;
    const int wn      = warp_id & 1;
    const int m0      = blockIdx.x * 32;
    const int n_tiles = d_in >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_g, frag_u;
    wmma::fill_fragment(frag_g, 0.0f);
    wmma::fill_fragment(frag_u, 0.0f);

    float *tmp = s_tmp[warp_id];
    const __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    const bool active_n = (wn * 16 < m);

    for (int b = 0; b < n_tiles; b++) {
        const size_t k_off = (size_t)b * 256;
        /* Gather up to 32 tokens ONCE into s_X (reused by both W_gate and W_up!) */
        for (int j = warp_id; j < 32; j += 4) {
            __half2 *dst2 = (__half2 *)s_X[j];
            if (j < m) {
                int t = tok_idx ? tok_idx[j] : j;
                const float2 *x2 = (const float2 *)(X + (size_t)t * d_in + k_off);
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(x2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        /* W_gate -> s_W */
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < d_ff) {
                dequant_tile_256<WTYPE>(W_gate + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        __syncthreads();
        if (active_n) {
            #pragma unroll
            for (int kk = 0; kk < 256; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
                wmma::load_matrix_sync(frag_a, &s_X[wn * 16][kk], 264);
                wmma::load_matrix_sync(frag_b, &s_W[wm * 16][kk], 264);
                wmma::mma_sync(frag_g, frag_a, frag_b, frag_g);
            }
        }
        __syncthreads();
        /* W_up -> s_W (reuses s_X already in smem!) */
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < d_ff) {
                dequant_tile_256<WTYPE>(W_up + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        __syncthreads();
        if (active_n) {
            #pragma unroll
            for (int kk = 0; kk < 256; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
                wmma::load_matrix_sync(frag_a, &s_X[wn * 16][kk], 264);
                wmma::load_matrix_sync(frag_b, &s_W[wm * 16][kk], 264);
                wmma::mma_sync(frag_u, frag_a, frag_b, frag_u);
            }
        }
        __syncthreads();
    }

    if (active_n) {
        float *s_Cg = (float *)s_W + warp_id * 256;
        float *s_Cu = (float *)s_W + 1024 + warp_id * 256;
        wmma::store_matrix_sync(s_Cg, frag_g, 16, wmma::mem_row_major);
        wmma::store_matrix_sync(s_Cu, frag_u, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int j  = wn * 16 + (idx >> 4);
            int ri = m0 + wm * 16 + (idx & 15);
            if (j < m && ri < d_ff) mid_out[(size_t)j * d_ff + ri] = dev_silu(s_Cg[idx]) * s_Cu[idx];
        }
    }
}

template <int WTYPE>
__global__ void expert_gu_swiglu_wmma_32x64_kernel(const uint8_t * __restrict__ W_gate,
                                                   const uint8_t * __restrict__ W_up,
                                                   const float * __restrict__ X,
                                                   float * __restrict__ mid_out,
                                                   const int32_t * __restrict__ tok_idx,
                                                   int m, int d_ff, int d_in, size_t row_bytes) {
    __shared__ __align__(16) __half s_W[32][264];
    __shared__ __align__(16) __half s_X[64][136];
    __shared__ __align__(16) float  s_tmp[4][256];

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int wm      = warp_id >> 1;
    const int wn      = warp_id & 1;
    const int m0      = blockIdx.x * 32;
    const int j0      = blockIdx.y * 64;
    const int n_tiles = d_in >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fg0, fg1, fu0, fu1;
    wmma::fill_fragment(fg0, 0.0f); wmma::fill_fragment(fg1, 0.0f);
    wmma::fill_fragment(fu0, 0.0f); wmma::fill_fragment(fu1, 0.0f);

    float *tmp = s_tmp[warp_id];
    const __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    const bool has_t0 = (j0 + wn * 32 < m);
    const bool has_t1 = (j0 + wn * 32 + 16 < m);

    for (int b = 0; b < n_tiles; b++) {
        /* 1. Dequant W_gate -> s_W */
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < d_ff) {
                dequant_tile_256<WTYPE>(W_gate + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const size_t k_off = (size_t)b * 256 + (size_t)h * 128;
            for (int j = warp_id; j < 64; j += 4) {
                __half2 *dst2 = (__half2 *)s_X[j];
                int gj = j0 + j;
                if (gj < m) {
                    int t = tok_idx ? tok_idx[gj] : gj;
                    const float2 *x2 = (const float2 *)(X + (size_t)t * d_in + k_off);
                    dst2[lane] = __float22half2_rn(x2[lane]);
                    dst2[lane + 32] = __float22half2_rn(x2[lane + 32]);
                } else {
                    dst2[lane] = z2; dst2[lane + 32] = z2;
                }
            }
            __syncthreads();
            if (has_t0) {
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &s_W[wm * 16][h * 128 + kk], 264);
                    wmma::load_matrix_sync(fa, &s_X[wn * 32][kk], 136);
                    wmma::mma_sync(fg0, fa, fb, fg0);
                    if (has_t1) {
                        wmma::load_matrix_sync(fa, &s_X[wn * 32 + 16][kk], 136);
                        wmma::mma_sync(fg1, fa, fb, fg1);
                    }
                }
            }
            __syncthreads();
        }
        /* 2. Dequant W_up -> s_W (reuses half h=1 already in s_X first!) */
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < d_ff) {
                dequant_tile_256<WTYPE>(W_up + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        __syncthreads();
        if (has_t0) {
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &s_W[wm * 16][128 + kk], 264);
                wmma::load_matrix_sync(fa, &s_X[wn * 32][kk], 136);
                wmma::mma_sync(fu0, fa, fb, fu0);
                if (has_t1) {
                    wmma::load_matrix_sync(fa, &s_X[wn * 32 + 16][kk], 136);
                    wmma::mma_sync(fu1, fa, fb, fu1);
                }
            }
        }
        __syncthreads();
        /* Reload half h=0 into s_X for W_up */
        const size_t k_off0 = (size_t)b * 256;
        for (int j = warp_id; j < 64; j += 4) {
            __half2 *dst2 = (__half2 *)s_X[j];
            int gj = j0 + j;
            if (gj < m) {
                int t = tok_idx ? tok_idx[gj] : gj;
                const float2 *x2 = (const float2 *)(X + (size_t)t * d_in + k_off0);
                dst2[lane] = __float22half2_rn(x2[lane]);
                dst2[lane + 32] = __float22half2_rn(x2[lane + 32]);
            } else {
                dst2[lane] = z2; dst2[lane + 32] = z2;
            }
        }
        __syncthreads();
        if (has_t0) {
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &s_W[wm * 16][kk], 264);
                wmma::load_matrix_sync(fa, &s_X[wn * 32][kk], 136);
                wmma::mma_sync(fu0, fa, fb, fu0);
                if (has_t1) {
                    wmma::load_matrix_sync(fa, &s_X[wn * 32 + 16][kk], 136);
                    wmma::mma_sync(fu1, fa, fb, fu1);
                }
            }
        }
        __syncthreads();
    }

    if (has_t0) {
        float *s_Cg = (float *)s_W + warp_id * 256;
        float *s_Cu = (float *)s_W + 1024 + warp_id * 256;
        wmma::store_matrix_sync(s_Cg, fg0, 16, wmma::mem_row_major);
        wmma::store_matrix_sync(s_Cu, fu0, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int gj = j0 + wn * 32 + (idx >> 4);
            int ri = m0 + wm * 16 + (idx & 15);
            if (gj < m && ri < d_ff) mid_out[(size_t)gj * d_ff + ri] = dev_silu(s_Cg[idx]) * s_Cu[idx];
        }
        if (has_t1) {
            __syncwarp();
            wmma::store_matrix_sync(s_Cg, fg1, 16, wmma::mem_row_major);
            wmma::store_matrix_sync(s_Cu, fu1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                int gj = j0 + wn * 32 + 16 + (idx >> 4);
                int ri = m0 + wm * 16 + (idx & 15);
                if (gj < m && ri < d_ff) mid_out[(size_t)gj * d_ff + ri] = dev_silu(s_Cg[idx]) * s_Cu[idx];
            }
        }
    }
}

template <int WTYPE>
__global__ void expert_down_wmma_32x16_kernel(const uint8_t * __restrict__ W_down,
                                              const float * __restrict__ mid_in,
                                              float * __restrict__ out_batch,
                                              const int32_t * __restrict__ tok_idx,
                                              const float * __restrict__ tok_w,
                                              int m, int d_out, int d_ff, size_t row_bytes, int zero_first) {
    __shared__ __align__(16) __half s_W[32][264];
    __shared__ __align__(16) __half s_X[16][264];
    __shared__ __align__(16) float  s_tmp[4][256];

    const int warp_id = threadIdx.x >> 5; /* 0..3 */
    const int lane    = threadIdx.x & 31;
    const int wm      = warp_id >> 1;     /* 0 = rows 0..15, 1 = rows 16..31 */
    const int wk      = warp_id & 1;      /* 0 = kk 0..127,  1 = kk 128..255 */
    const int m0      = blockIdx.x * 32;
    const int n_tiles = d_ff >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    float *tmp = s_tmp[warp_id];
    const __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));

    for (int j = warp_id; j < 16; j += 4) {
        if (j >= m) {
            __half2 *dst2 = (__half2 *)s_X[j];
            #pragma unroll
            for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
        }
    }

    for (int b = 0; b < n_tiles; b++) {
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < d_out) {
                dequant_tile_256<WTYPE>(W_down + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        const size_t k_off = (size_t)b * 256;
        for (int j = warp_id; j < m; j += 4) {
            __half2 *dst2 = (__half2 *)s_X[j];
            const float2 *m2 = (const float2 *)(mid_in + (size_t)j * d_ff + k_off);
            #pragma unroll
            for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(m2[lane + i * 32]);
        }
        __syncthreads();

        const int k0 = wk * 128;
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
            wmma::load_matrix_sync(frag_a, &s_X[0][k0 + kk], 264);
            wmma::load_matrix_sync(frag_b, &s_W[wm * 16][k0 + kk], 264);
            wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
        }
        __syncthreads();
    }

    float *s_C = (float *)s_W;
    wmma::store_matrix_sync(s_C + warp_id * 256, frag_c, 16, wmma::mem_row_major);
    __syncthreads();
    const int wm_out = threadIdx.x >> 6; /* 0 or 1 */
    const int t64    = threadIdx.x & 63;
    for (int idx = t64; idx < 256; idx += 64) {
        int j  = idx >> 4;
        int ri = m0 + wm_out * 16 + (idx & 15);
        if (j < m && ri < d_out) {
            int t = tok_idx ? tok_idx[j] : j;
            float val = (s_C[(wm_out * 2) * 256 + idx] + s_C[(wm_out * 2 + 1) * 256 + idx]) * tok_w[j];
            if (zero_first) out_batch[(size_t)t * d_out + ri]  = val;
            else            out_batch[(size_t)t * d_out + ri] += val;
        }
    }
}

template <int WTYPE>
__global__ void expert_down_wmma_32x32_kernel(const uint8_t * __restrict__ W_down,
                                              const float * __restrict__ mid_in,
                                              float * __restrict__ out_batch,
                                              const int32_t * __restrict__ tok_idx,
                                              const float * __restrict__ tok_w,
                                              int m, int d_out, int d_ff, size_t row_bytes, int zero_first) {
    __shared__ __align__(16) __half s_W[32][264];
    __shared__ __align__(16) __half s_X[32][264];
    __shared__ __align__(16) float  s_tmp[4][256];

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int wm      = warp_id >> 1;
    const int wn      = warp_id & 1;
    const int m0      = blockIdx.x * 32;
    const int n_tiles = d_ff >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c;
    wmma::fill_fragment(frag_c, 0.0f);

    float *tmp = s_tmp[warp_id];
    const __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    const bool active_n = (wn * 16 < m);

    for (int b = 0; b < n_tiles; b++) {
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < d_out) {
                dequant_tile_256<WTYPE>(W_down + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        const size_t k_off = (size_t)b * 256;
        for (int j = warp_id; j < 32; j += 4) {
            __half2 *dst2 = (__half2 *)s_X[j];
            if (j < m) {
                const float2 *m2 = (const float2 *)(mid_in + (size_t)j * d_ff + k_off);
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(m2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        __syncthreads();
        if (active_n) {
            #pragma unroll
            for (int kk = 0; kk < 256; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
                wmma::load_matrix_sync(frag_a, &s_X[wn * 16][kk], 264);
                wmma::load_matrix_sync(frag_b, &s_W[wm * 16][kk], 264);
                wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
            }
        }
        __syncthreads();
    }

    if (active_n) {
        float *s_C = (float *)s_W + warp_id * 256;
        wmma::store_matrix_sync(s_C, frag_c, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int j  = wn * 16 + (idx >> 4);
            int ri = m0 + wm * 16 + (idx & 15);
            if (j < m && ri < d_out) {
                int t = tok_idx ? tok_idx[j] : j;
                float val = s_C[idx] * tok_w[j];
                if (zero_first) out_batch[(size_t)t * d_out + ri]  = val;
                else            out_batch[(size_t)t * d_out + ri] += val;
            }
        }
    }
}

template <int WTYPE>
__global__ void expert_down_wmma_32x64_kernel(const uint8_t * __restrict__ W_down,
                                              const float * __restrict__ mid_in,
                                              float * __restrict__ out_batch,
                                              const int32_t * __restrict__ tok_idx,
                                              const float * __restrict__ tok_w,
                                              int m, int d_out, int d_ff, size_t row_bytes, int zero_first) {
    __shared__ __align__(16) __half s_W[32][264];
    __shared__ __align__(16) __half s_X[64][136];
    __shared__ __align__(16) float  s_tmp[4][256];

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int wm      = warp_id >> 1;
    const int wn      = warp_id & 1;
    const int m0      = blockIdx.x * 32;
    const int j0      = blockIdx.y * 64;
    const int n_tiles = d_ff >> 8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_c0, frag_c1;
    wmma::fill_fragment(frag_c0, 0.0f);
    wmma::fill_fragment(frag_c1, 0.0f);

    float *tmp = s_tmp[warp_id];
    const __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    const bool has_t0 = (j0 + wn * 32 < m);
    const bool has_t1 = (j0 + wn * 32 + 16 < m);

    for (int b = 0; b < n_tiles; b++) {
        for (int r = warp_id; r < 32; r += 4) {
            int row = m0 + r;
            __half2 *dst2 = (__half2 *)s_W[r];
            if (row < d_out) {
                dequant_tile_256<WTYPE>(W_down + (size_t)row * row_bytes, b, tmp, lane);
                const float2 *src2 = (const float2 *)tmp;
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = __float22half2_rn(src2[lane + i * 32]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; i++) dst2[lane + i * 32] = z2;
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const size_t k_off = (size_t)b * 256 + (size_t)h * 128;
            for (int j = warp_id; j < 64; j += 4) {
                __half2 *dst2 = (__half2 *)s_X[j];
                int gj = j0 + j;
                if (gj < m) {
                    const float2 *m2 = (const float2 *)(mid_in + (size_t)gj * d_ff + k_off);
                    dst2[lane] = __float22half2_rn(m2[lane]);
                    dst2[lane + 32] = __float22half2_rn(m2[lane + 32]);
                } else {
                    dst2[lane] = z2; dst2[lane + 32] = z2;
                }
            }
            __syncthreads();
            if (has_t0) {
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag_b;
                    wmma::load_matrix_sync(frag_b, &s_W[wm * 16][h * 128 + kk], 264);
                    wmma::load_matrix_sync(frag_a, &s_X[wn * 32][kk], 136);
                    wmma::mma_sync(frag_c0, frag_a, frag_b, frag_c0);
                    if (has_t1) {
                        wmma::load_matrix_sync(frag_a, &s_X[wn * 32 + 16][kk], 136);
                        wmma::mma_sync(frag_c1, frag_a, frag_b, frag_c1);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (has_t0) {
        float *s_C = (float *)s_W + warp_id * 256;
        wmma::store_matrix_sync(s_C, frag_c0, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            int gj = j0 + wn * 32 + (idx >> 4);
            int ri = m0 + wm * 16 + (idx & 15);
            if (gj < m && ri < d_out) {
                int t = tok_idx ? tok_idx[gj] : gj;
                float val = s_C[idx] * tok_w[gj];
                if (zero_first) out_batch[(size_t)t * d_out + ri]  = val;
                else            out_batch[(size_t)t * d_out + ri] += val;
            }
        }
        if (has_t1) {
            __syncwarp();
            wmma::store_matrix_sync(s_C, frag_c1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                int gj = j0 + wn * 32 + 16 + (idx >> 4);
                int ri = m0 + wm * 16 + (idx & 15);
                if (gj < m && ri < d_out) {
                    int t = tok_idx ? tok_idx[gj] : gj;
                    float val = s_C[idx] * tok_w[gj];
                    if (zero_first) out_batch[(size_t)t * d_out + ri]  = val;
                    else            out_batch[(size_t)t * d_out + ri] += val;
                }
            }
        }
    }
}

static void launch_expert_gu_indexed(const void *d_Wg, const void *d_Wu, uint16_t gu_type,
                                     const float *d_x, float *d_mid, const int32_t *d_tok_idx,
                                     int m, int d_ff, int d_in, cudaStream_t stream) {
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(gu_type, &bs, &ts);
    size_t rb = (size_t)(d_in / (int)bs) * (size_t)ts;
    const uint8_t *Wg = (const uint8_t *)d_Wg, *Wu = (const uint8_t *)d_Wu;
    if (m <= 16) {
        int blocks16 = (d_ff + 15) / 16;
        switch (gu_type) {
            case Q4_TYPE_Q8_0:   expert_gu_swiglu_wmma_16x16_kernel<Q4_TYPE_Q8_0>  <<<blocks16, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_IQ3_S:  expert_gu_swiglu_wmma_16x16_kernel<Q4_TYPE_IQ3_S> <<<blocks16, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_IQ4_XS: expert_gu_swiglu_wmma_16x16_kernel<Q4_TYPE_IQ4_XS><<<blocks16, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_Q4_K:   expert_gu_swiglu_wmma_16x16_kernel<Q4_TYPE_Q4_K>  <<<blocks16, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_T3_2:   expert_gu_swiglu_wmma_16x16_kernel<Q4_TYPE_T3_2>  <<<blocks16, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_P5_1:   expert_gu_swiglu_wmma_16x16_kernel<Q4_TYPE_P5_1>  <<<blocks16, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_U27_1:  expert_gu_swiglu_wmma_16x16_kernel<Q4_TYPE_U27_1> <<<blocks16, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            default: fprintf(stderr, "expert_gu_indexed: unsupported type %u\n", gu_type); break;
        }
    } else if (m <= 32) {
        int blocks = (d_ff + 31) / 32;
        switch (gu_type) {
            case Q4_TYPE_Q8_0:   expert_gu_swiglu_wmma_32x32_kernel<Q4_TYPE_Q8_0>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_IQ3_S:  expert_gu_swiglu_wmma_32x32_kernel<Q4_TYPE_IQ3_S> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_IQ4_XS: expert_gu_swiglu_wmma_32x32_kernel<Q4_TYPE_IQ4_XS><<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_Q4_K:   expert_gu_swiglu_wmma_32x32_kernel<Q4_TYPE_Q4_K>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_T3_2:   expert_gu_swiglu_wmma_32x32_kernel<Q4_TYPE_T3_2>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_P5_1:   expert_gu_swiglu_wmma_32x32_kernel<Q4_TYPE_P5_1>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_U27_1:  expert_gu_swiglu_wmma_32x32_kernel<Q4_TYPE_U27_1> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            default: fprintf(stderr, "expert_gu_indexed: unsupported type %u\n", gu_type); break;
        }
    } else {
        dim3 blocks((d_ff + 31) / 32, (m + 63) / 64);
        switch (gu_type) {
            case Q4_TYPE_Q8_0:   expert_gu_swiglu_wmma_32x64_kernel<Q4_TYPE_Q8_0>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_IQ3_S:  expert_gu_swiglu_wmma_32x64_kernel<Q4_TYPE_IQ3_S> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_IQ4_XS: expert_gu_swiglu_wmma_32x64_kernel<Q4_TYPE_IQ4_XS><<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_Q4_K:   expert_gu_swiglu_wmma_32x64_kernel<Q4_TYPE_Q4_K>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_T3_2:   expert_gu_swiglu_wmma_32x64_kernel<Q4_TYPE_T3_2>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_P5_1:   expert_gu_swiglu_wmma_32x64_kernel<Q4_TYPE_P5_1>  <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            case Q4_TYPE_U27_1:  expert_gu_swiglu_wmma_32x64_kernel<Q4_TYPE_U27_1> <<<blocks, 128, 0, stream>>>(Wg, Wu, d_x, d_mid, d_tok_idx, m, d_ff, d_in, rb); break;
            default: fprintf(stderr, "expert_gu_indexed: unsupported type %u\n", gu_type); break;
        }
    }
}

static void launch_expert_down_indexed(const void *d_Wd, uint16_t down_type,
                                       const float *d_mid, float *d_out,
                                       const int32_t *d_tok_idx, const float *d_tok_w,
                                       int m, int d_out_dim, int d_ff, int zero_first, cudaStream_t stream) {
    uint32_t bs = 0, ts = 0;
    q4_type_block_info(down_type, &bs, &ts);
    size_t rb = (size_t)(d_ff / (int)bs) * (size_t)ts;
    int blocks = (d_out_dim + 31) / 32;
    const uint8_t *Wd = (const uint8_t *)d_Wd;
    if (m <= 16) {
        switch (down_type) {
            case Q4_TYPE_Q4_K:    expert_down_wmma_32x16_kernel<Q4_TYPE_Q4_K>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_Q4_K_P3: expert_down_wmma_32x16_kernel<Q4_TYPE_Q4_K_P3><<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_Q4_K_P2: expert_down_wmma_32x16_kernel<Q4_TYPE_Q4_K_P2><<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_Q8_0:    expert_down_wmma_32x16_kernel<Q4_TYPE_Q8_0>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_T3_2:    expert_down_wmma_32x16_kernel<Q4_TYPE_T3_2>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_P5_1:    expert_down_wmma_32x16_kernel<Q4_TYPE_P5_1>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_U27_1:   expert_down_wmma_32x16_kernel<Q4_TYPE_U27_1>  <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            default: fprintf(stderr, "expert_down_indexed: unsupported type %u\n", down_type); break;
        }
    } else if (m <= 32) {
        switch (down_type) {
            case Q4_TYPE_Q4_K:    expert_down_wmma_32x32_kernel<Q4_TYPE_Q4_K>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_Q4_K_P3: expert_down_wmma_32x32_kernel<Q4_TYPE_Q4_K_P3><<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_Q4_K_P2: expert_down_wmma_32x32_kernel<Q4_TYPE_Q4_K_P2><<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_Q8_0:    expert_down_wmma_32x32_kernel<Q4_TYPE_Q8_0>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_T3_2:    expert_down_wmma_32x32_kernel<Q4_TYPE_T3_2>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_P5_1:    expert_down_wmma_32x32_kernel<Q4_TYPE_P5_1>   <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_U27_1:   expert_down_wmma_32x32_kernel<Q4_TYPE_U27_1>  <<<blocks, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            default: fprintf(stderr, "expert_down_indexed: unsupported type %u\n", down_type); break;
        }
    } else {
        dim3 grid((d_out_dim + 31) / 32, (m + 63) / 64);
        switch (down_type) {
            case Q4_TYPE_Q4_K:    expert_down_wmma_32x64_kernel<Q4_TYPE_Q4_K>   <<<grid, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_Q4_K_P3: expert_down_wmma_32x64_kernel<Q4_TYPE_Q4_K_P3><<<grid, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_Q4_K_P2: expert_down_wmma_32x64_kernel<Q4_TYPE_Q4_K_P2><<<grid, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_Q8_0:    expert_down_wmma_32x64_kernel<Q4_TYPE_Q8_0>   <<<grid, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_T3_2:    expert_down_wmma_32x64_kernel<Q4_TYPE_T3_2>   <<<grid, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_P5_1:    expert_down_wmma_32x64_kernel<Q4_TYPE_P5_1>   <<<grid, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            case Q4_TYPE_U27_1:   expert_down_wmma_32x64_kernel<Q4_TYPE_U27_1>  <<<grid, 128, 0, stream>>>(Wd, d_mid, d_out, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, rb, zero_first); break;
            default: fprintf(stderr, "expert_down_indexed: unsupported type %u\n", down_type); break;
        }
    }
}

extern "C" void q4_cuda_shexp_batch(const void *d_W_gate, const void *d_W_up, const void *d_W_down,
                                    uint16_t gu_type, uint16_t down_type,
                                    const float *d_x_batch, float *d_mid_batch, float *d_out_batch,
                                    const float *d_dev_scales_batch, const float *d_hdmd_512,
                                    int d_out_dim, int d_ff, int d_in,
                                    int B, cudaStream_t stream) {
    launch_expert_gu_indexed(d_W_gate, d_W_up, gu_type, d_x_batch, d_mid_batch, NULL, B, d_ff, d_in, stream);
    if (d_hdmd_512) q4_cuda_hadamard_strided(d_mid_batch, d_mid_batch, d_hdmd_512, d_ff, d_ff, 512, B, stream);
    launch_expert_down_indexed(d_W_down, down_type, d_mid_batch, d_out_batch, NULL, d_dev_scales_batch, B, d_out_dim, d_ff, 1, stream);
}

extern "C" void q4_cuda_expert_indexed_accum(const void *d_W_gate, const void *d_W_up, const void *d_W_down,
                                             uint16_t gu_type, uint16_t down_type,
                                             const float *d_x_batch, float *d_mid_batch, float *d_out_batch,
                                             const int32_t *d_tok_idx, const float *d_tok_w,
                                             const float *d_hdmd_512, int m,
                                             int d_out_dim, int d_ff, int d_in, cudaStream_t stream) {
    if (m <= 0) return;
    launch_expert_gu_indexed(d_W_gate, d_W_up, gu_type, d_x_batch, d_mid_batch, d_tok_idx, m, d_ff, d_in, stream);
    if (d_hdmd_512) q4_cuda_hadamard_strided(d_mid_batch, d_mid_batch, d_hdmd_512, d_ff, d_ff, 512, m, stream);
    launch_expert_down_indexed(d_W_down, down_type, d_mid_batch, d_out_batch, d_tok_idx, d_tok_w, m, d_out_dim, d_ff, 0, stream);
}

/* ============================================================================
 * 10. Batched Elementwise, Hyper-Connections, PLE, Register-Resident DeltaNet,
 *     Causal GQA, Router, Shared-Expert Gate, and MTP EH-Prep Kernels (B <= 64)
 * ============================================================================ */

__global__ void dequant_iq4_nl_batch_kernel(const uint8_t * __restrict__ table,
                                            const int32_t * __restrict__ tok_ids,
                                            float * __restrict__ out_batch,
                                            int n_elems, size_t row_bytes) {
    int t   = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    const uint8_t *raw = table + (size_t)tok_ids[t] * row_bytes;
    int b = idx >> 5, el = idx & 31;
    const uint8_t *blk = raw + (size_t)b * 18;
    float d = load_f16_u8(blk);
    uint8_t q = blk[2 + (el & 15)];
    int nib = (el < 16) ? (q & 0xF) : (q >> 4);
    out_batch[(size_t)t * n_elems + idx] = d * (float)c_kvalues_iq4nl[nib];
}

extern "C" void q4_cuda_dequant_iq4_nl_batch(const void *d_table, const int32_t *d_tok_ids,
                                             float *d_out_batch, int B, int n_elems, cudaStream_t stream) {
    size_t row_bytes = (size_t)(n_elems / 32) * 18;
    dim3 grid((n_elems + 255) / 256, B);
    dequant_iq4_nl_batch_kernel<<<grid, 256, 0, stream>>>((const uint8_t *)d_table, d_tok_ids, d_out_batch, n_elems, row_bytes);
}

extern "C" void q4_cuda_dequant_embd_batch(const void *d_table, uint16_t w_type, const int32_t *d_tok_ids,
                                           float *d_out_batch, int B, int n_elems, cudaStream_t stream) {
    if (w_type == Q4_TYPE_U27_1) {
        size_t row_bytes = (size_t)(n_elems / 128) * 80;
        dim3 grid((n_elems + 255) / 256, B);
        dequant_u27_1_batch_kernel<<<grid, 256, 0, stream>>>((const uint8_t *)d_table, d_tok_ids, d_out_batch, n_elems, row_bytes);
    } else {
        q4_cuda_dequant_iq4_nl_batch(d_table, d_tok_ids, d_out_batch, B, n_elems, stream);
    }
}

__global__ void dequant_iq4_nl_ple_batch_kernel(const uint8_t * __restrict__ raw_strided2k,
                                                float * __restrict__ out_batch) {
    int t   = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Q4_D_MODEL) return;
    const uint8_t *raw = raw_strided2k + (size_t)t * 2048;
    int b = idx >> 5, el = idx & 31;
    const uint8_t *blk = raw + (size_t)b * 18;
    float d = load_f16_u8(blk);
    uint8_t q = blk[2 + (el & 15)];
    int nib = (el < 16) ? (q & 0xF) : (q >> 4);
    out_batch[(size_t)t * Q4_D_MODEL + idx] = d * (float)c_kvalues_iq4nl[nib];
}

extern "C" void q4_cuda_dequant_iq4_nl_ple_batch(const void *d_raw_strided2k, float *d_out_batch,
                                                 int B, cudaStream_t stream) {
    dim3 grid(Q4_D_MODEL / 256, B);
    dequant_iq4_nl_ple_batch_kernel<<<grid, 256, 0, stream>>>((const uint8_t *)d_raw_strided2k, d_out_batch);
}

__global__ void hc_init_batch_kernel(const float * __restrict__ embd_batch,
                                     float * __restrict__ res_hc_batch) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Q4_D_MODEL) {
        float v = embd_batch[(size_t)t * Q4_D_MODEL + i];
        float *dst = res_hc_batch + (size_t)t * Q4_HC_DIM;
        dst[0 * Q4_D_MODEL + i] = v;
        dst[1 * Q4_D_MODEL + i] = v;
        dst[2 * Q4_D_MODEL + i] = v;
        dst[3 * Q4_D_MODEL + i] = v;
    }
}

extern "C" void q4_cuda_hc_init_batch(const float *d_embd_batch, float *d_res_hc_batch, int B, cudaStream_t stream) {
    dim3 grid(Q4_D_MODEL / 256, B);
    hc_init_batch_kernel<<<grid, 256, 0, stream>>>(d_embd_batch, d_res_hc_batch);
}

__global__ void hc_grouped_rmsnorm_batch_kernel(const float * __restrict__ in_batch,
                                                const float * __restrict__ gamma,
                                                float * __restrict__ out_batch, float eps) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float *x = in_batch  + (size_t)t * Q4_HC_DIM + c * Q4_D_MODEL;
    const float *g = gamma     + c * Q4_D_MODEL;
    float       *y = out_batch + (size_t)t * Q4_HC_DIM + c * Q4_D_MODEL;
    float ss = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) ss = fmaf(x[i], x[i], ss);
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) smem[0] = rsqrtf(v / (float)Q4_D_MODEL + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < Q4_D_MODEL; i += 256) y[i] = x[i] * inv * g[i];
}

extern "C" void q4_cuda_hc_grouped_rmsnorm_batch(const float *d_in_batch, const float *d_gamma,
                                                 float *d_out_batch, int B, float eps, cudaStream_t stream) {
    dim3 grid(Q4_HC_COUNT, B);
    hc_grouped_rmsnorm_batch_kernel<<<grid, 256, 0, stream>>>(d_in_batch, d_gamma, d_out_batch, eps);
}

__global__ void silu_inplace_strided_kernel(float * __restrict__ x, int n, int stride) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float *p = x + (size_t)t * stride + i;
        *p = dev_silu(*p);
    }
}

extern "C" void q4_cuda_silu_inplace_strided(float *d_x, int n, int stride, int B, cudaStream_t stream) {
    dim3 grid((n + 255) / 256, B);
    silu_inplace_strided_kernel<<<grid, 256, 0, stream>>>(d_x, n, stride);
}

__global__ void hc_pre_gated_mean_batch_kernel(const float * __restrict__ xn_batch,
                                               const float * __restrict__ gate_batch,
                                               float * __restrict__ mixed_batch) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q4_D_MODEL) return;
    const float *xn = xn_batch   + (size_t)t * Q4_HC_DIM;
    const float *gt = gate_batch + (size_t)t * Q4_HC_DIM;
    float s = 0.0f;
    #pragma unroll
    for (int c = 0; c < Q4_HC_COUNT; c++) s = fmaf(xn[c * Q4_D_MODEL + i], dev_sigmoid(gt[c * Q4_D_MODEL + i]), s);
    mixed_batch[(size_t)t * Q4_D_MODEL + i] = s * 0.25f;
}

extern "C" void q4_cuda_hc_pre_gated_mean_batch(const float *d_xn_batch, const float *d_gate_batch,
                                                float *d_mixed_batch, int B, cudaStream_t stream) {
    dim3 grid(Q4_D_MODEL / 256, B);
    hc_pre_gated_mean_batch_kernel<<<grid, 256, 0, stream>>>(d_xn_batch, d_gate_batch, d_mixed_batch);
}

__global__ void hc_combine_batch_kernel(float * __restrict__ res_hc_batch,
                                        const float * __restrict__ block_out_batch,
                                        const float * __restrict__ lo_inj_batch,
                                        int lo_stride) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Q4_D_MODEL) return;
    float b = block_out_batch[(size_t)t * Q4_D_MODEL + i];
    const float *inj = lo_inj_batch + (size_t)t * lo_stride + Q4_HC_LOW_RANK;
    float *res = res_hc_batch + (size_t)t * Q4_HC_DIM;
    #pragma unroll
    for (int c = 0; c < Q4_HC_COUNT; c++) {
        res[c * Q4_D_MODEL + i] = fmaf(2.0f * dev_sigmoid(inj[c]), b, res[c * Q4_D_MODEL + i]);
    }
}

extern "C" void q4_cuda_hc_combine_batch(float *d_res_hc_batch, const float *d_block_out_batch,
                                         const float *d_lo_inj_batch, int lo_stride, int B, cudaStream_t stream) {
    dim3 grid(Q4_D_MODEL / 256, B);
    hc_combine_batch_kernel<<<grid, 256, 0, stream>>>(d_res_hc_batch, d_block_out_batch, d_lo_inj_batch, lo_stride);
}

__global__ void ple_gated_value_batch_kernel(const float * __restrict__ key_batch,
                                             const float * __restrict__ val_batch,
                                             const float * __restrict__ hidden_batch,
                                             const float * __restrict__ norm_key,
                                             const float * __restrict__ norm_query,
                                             float * __restrict__ gated_batch, float eps) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float *k   = key_batch    + (size_t)t * Q4_HC_DIM + c * Q4_D_MODEL;
    const float *val = val_batch    + (size_t)t * Q4_D_MODEL;
    const float *q   = hidden_batch + (size_t)t * Q4_HC_DIM + c * Q4_D_MODEL;
    const float *nk  = norm_key     + c * Q4_D_MODEL;
    const float *nq  = norm_query   + c * Q4_D_MODEL;
    float       *out = gated_batch  + (size_t)t * Q4_HC_DIM + c * Q4_D_MODEL;

    float ssk = 0.0f, ssq = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) { ssk = fmaf(k[i], k[i], ssk); ssq = fmaf(q[i], q[i], ssq); }
    ssk = warp_reduce_sum(ssk); ssq = warp_reduce_sum(ssq);
    __shared__ float smk[8], smq[8], inv_k, inv_q, gate_c;
    if ((tid & 31) == 0) { smk[tid >> 5] = ssk; smq[tid >> 5] = ssq; }
    __syncthreads();
    if (tid < 32) {
        float vk = warp_reduce_sum((tid < 8) ? smk[tid] : 0.0f);
        float vq = warp_reduce_sum((tid < 8) ? smq[tid] : 0.0f);
        if (tid == 0) { inv_k = rsqrtf(vk / (float)Q4_D_MODEL + eps); inv_q = rsqrtf(vq / (float)Q4_D_MODEL + eps); }
    }
    __syncthreads();
    float dot = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) dot = fmaf((k[i] * inv_k * nk[i]), (q[i] * inv_q * nq[i]), dot);
    dot = warp_reduce_sum(dot);
    if ((tid & 31) == 0) smk[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float dsum = warp_reduce_sum((tid < 8) ? smk[tid] : 0.0f);
        if (tid == 0) {
            float sc = dsum * rsqrtf((float)Q4_D_MODEL);
            float sg = copysignf(sqrtf(fabsf(sc) + eps), sc);
            gate_c = dev_sigmoid(sg);
        }
    }
    __syncthreads();
    float gv = gate_c;
    for (int i = tid; i < Q4_D_MODEL; i += 256) out[i] = val[i] * gv;
}

extern "C" void q4_cuda_ple_gated_value_batch(const float *d_key_batch, const float *d_val_batch,
                                              const float *d_hidden_batch,
                                              const float *d_norm_key, const float *d_norm_query,
                                              float *d_gated_batch, int B, float eps, cudaStream_t stream) {
    dim3 grid(Q4_HC_COUNT, B);
    ple_gated_value_batch_kernel<<<grid, 256, 0, stream>>>(d_key_batch, d_val_batch, d_hidden_batch,
                                                           d_norm_key, d_norm_query, d_gated_batch, eps);
}

/* Register-resident PLE dilated conv1d (dilation=3, 9 frames in registers across all B tokens!) */
__global__ void ple_dilated_conv_add_batch_kernel(float * __restrict__ res_hc_batch,
                                                  const float * __restrict__ gated_batch,
                                                  const float * __restrict__ normed_batch,
                                                  const __half * __restrict__ conv_w,
                                                  float * __restrict__ hist, int B) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= Q4_HC_DIM) return;

    float h0 = hist[0 * Q4_HC_DIM + ch], h1 = hist[1 * Q4_HC_DIM + ch], h2 = hist[2 * Q4_HC_DIM + ch];
    float h3 = hist[3 * Q4_HC_DIM + ch], h4 = hist[4 * Q4_HC_DIM + ch], h5 = hist[5 * Q4_HC_DIM + ch];
    float h6 = hist[6 * Q4_HC_DIM + ch], h7 = hist[7 * Q4_HC_DIM + ch], h8 = hist[8 * Q4_HC_DIM + ch];

    const __half *w = conv_w + ch * 4;
    float w0 = __half2float(w[0]), w1 = __half2float(w[1]), w2 = __half2float(w[2]), w3 = __half2float(w[3]);

    for (int t = 0; t < B; t++) {
        size_t off = (size_t)t * Q4_HC_DIM + ch;
        float cur = normed_batch[off];
        float acc = w0 * h0 + w1 * h3 + w2 * h6 + w3 * cur;
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = cur;
        res_hc_batch[off] += gated_batch[off] + dev_silu(acc);
    }

    hist[0 * Q4_HC_DIM + ch] = h0; hist[1 * Q4_HC_DIM + ch] = h1; hist[2 * Q4_HC_DIM + ch] = h2;
    hist[3 * Q4_HC_DIM + ch] = h3; hist[4 * Q4_HC_DIM + ch] = h4; hist[5 * Q4_HC_DIM + ch] = h5;
    hist[6 * Q4_HC_DIM + ch] = h6; hist[7 * Q4_HC_DIM + ch] = h7; hist[8 * Q4_HC_DIM + ch] = h8;
}

extern "C" void q4_cuda_ple_conv_add_batch(float *d_res_hc_batch, const float *d_gated_batch,
                                           const float *d_norm_conv, const void *d_conv_w_f16,
                                           float *d_ple_hist_9x8192, float *d_tmp_normed_batch,
                                           int B, float eps, cudaStream_t stream) {
    q4_cuda_hc_grouped_rmsnorm_batch(d_gated_batch, d_norm_conv, d_tmp_normed_batch, B, eps, stream);
    ple_dilated_conv_add_batch_kernel<<<Q4_HC_DIM / 256, 256, 0, stream>>>(
        d_res_hc_batch, d_gated_batch, d_tmp_normed_batch, (const __half *)d_conv_w_f16, d_ple_hist_9x8192, B);
}

/* Register-resident SSM Conv1d+SiLU across all B tokens (reads/writes conv_state ONCE!) */
__global__ void ssm_conv_silu_batch_kernel(const float * __restrict__ qkvz_batch,
                                           float * __restrict__ conv_state,
                                           const float * __restrict__ conv_w,
                                           float * __restrict__ qkv_out_batch, int B) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= Q4_SSM_CONV_DIM) return;

    float h0 = conv_state[0 * Q4_SSM_CONV_DIM + ch];
    float h1 = conv_state[1 * Q4_SSM_CONV_DIM + ch];
    float h2 = conv_state[2 * Q4_SSM_CONV_DIM + ch];
    const float *w = conv_w + ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (int t = 0; t < B; t++) {
        float cur = qkvz_batch[(size_t)t * 12288 + ch];
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        h0 = h1; h1 = h2; h2 = cur;
        qkv_out_batch[(size_t)t * Q4_SSM_CONV_DIM + ch] = dev_silu(y);
    }

    conv_state[0 * Q4_SSM_CONV_DIM + ch] = h0;
    conv_state[1 * Q4_SSM_CONV_DIM + ch] = h1;
    conv_state[2 * Q4_SSM_CONV_DIM + ch] = h2;
}

extern "C" void q4_cuda_ssm_conv_silu_batch(const float *d_qkvz_batch, float *d_conv_state_3x8192,
                                            const float *d_conv_w_f32, float *d_qkv_out_batch,
                                            int B, cudaStream_t stream) {
    ssm_conv_silu_batch_kernel<<<Q4_SSM_CONV_DIM / 256, 256, 0, stream>>>(
        d_qkvz_batch, d_conv_state_3x8192, d_conv_w_f32, d_qkv_out_batch, B);
}

__global__ void ssm_l2_norm_qk_batch_kernel(float * __restrict__ qkv_batch, float eps) {
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    float *v = qkv_batch + (size_t)t * Q4_SSM_CONV_DIM + h * Q4_SSM_STATE_DIM;
    float v0 = v[lane + 0], v1 = v[lane + 32], v2 = v[lane + 64], v3 = v[lane + 96];
    float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    float inv = rsqrtf(__shfl_sync(0xFFFFFFFFU, ss, 0) + eps);
    v[lane + 0] = v0 * inv; v[lane + 32] = v1 * inv; v[lane + 64] = v2 * inv; v[lane + 96] = v3 * inv;
}

extern "C" void q4_cuda_ssm_l2_norm_qk_batch(float *d_qkv_out_batch, int B, float eps, cudaStream_t stream) {
    dim3 grid(32, B);
    ssm_l2_norm_qk_batch_kernel<<<grid, 32, 0, stream>>>(d_qkv_out_batch, eps);
}

/* Register-resident Gated DeltaNet Batch Step:
 * Loads each row of S[32, 128, 128] ONCE into 4 registers, steps through all B tokens in registers,
 * and writes S ONCE at the end -> B-fold (up to 64x!) reduction in DeltaNet state memory traffic! */
__global__ void ssm_deltanet_step_batch_kernel(const float * __restrict__ qkv_batch,
                                               const float * __restrict__ ba_batch,
                                               const float * __restrict__ dt_bias,
                                               const float * __restrict__ ssm_a,
                                               float * __restrict__ state,
                                               float * __restrict__ out_batch, int B) {
    const int hv      = blockIdx.x;
    const int hk      = hv % Q4_SSM_N_K_HEADS;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const float q_scale = rsqrtf((float)Q4_SSM_STATE_DIM);
    const float bias_h  = dt_bias[hv];
    const float a_h     = ssm_a[hv];

    float *S_h = state + (size_t)hv * (Q4_SSM_STATE_DIM * Q4_SSM_STATE_DIM);

    for (int j = blockIdx.y * 4 + warp_id; j < Q4_SSM_STATE_DIM; j += 16) {
        float *row = S_h + j * Q4_SSM_STATE_DIM;
        float s0 = row[lane +  0];
        float s1 = row[lane + 32];
        float s2 = row[lane + 64];
        float s3 = row[lane + 96];

        for (int t = 0; t < B; t++) {
            const float *qkv = qkv_batch + (size_t)t * Q4_SSM_CONV_DIM;
            const float *ba  = ba_batch  + (size_t)t * 64;
            const float *q_h = qkv + hk * Q4_SSM_STATE_DIM;
            const float *k_h = qkv + (Q4_SSM_N_K_HEADS + hk) * Q4_SSM_STATE_DIM;
            const float *v_h = qkv + (2 * Q4_SSM_N_K_HEADS) * Q4_SSM_STATE_DIM + hv * Q4_SSM_STATE_DIM;

            float beta  = dev_sigmoid(ba[hv]);
            float decay = expf(dev_softplus(ba[Q4_SSM_N_V_HEADS + hv] + bias_h) * a_h);

            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;

            float k0 = k_h[lane + 0], k1 = k_h[lane + 32], k2 = k_h[lane + 64], k3 = k_h[lane + 96];
            float pred = warp_reduce_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
            pred = __shfl_sync(0xFFFFFFFFU, pred, 0);

            float delta = (v_h[j] - pred) * beta;
            s0 = fmaf(delta, k0, s0);
            s1 = fmaf(delta, k1, s1);
            s2 = fmaf(delta, k2, s2);
            s3 = fmaf(delta, k3, s3);

            float out_j = warp_reduce_sum(s0 * q_h[lane + 0] + s1 * q_h[lane + 32]
                                        + s2 * q_h[lane + 64] + s3 * q_h[lane + 96]);
            if (lane == 0) {
                out_batch[(size_t)t * Q4_SSM_INNER_DIM + hv * Q4_SSM_STATE_DIM + j] = out_j * q_scale;
            }
        }

        row[lane +  0] = s0;
        row[lane + 32] = s1;
        row[lane + 64] = s2;
        row[lane + 96] = s3;
    }
}

extern "C" void q4_cuda_ssm_deltanet_step_batch(const float *d_qkv_batch, const float *d_ba_batch,
                                                const float *d_dt_bias, const float *d_ssm_a,
                                                float *d_state_32x128x128, float *d_out_batch,
                                                int B, cudaStream_t stream) {
    dim3 grid(Q4_SSM_N_V_HEADS, 4);
    ssm_deltanet_step_batch_kernel<<<grid, 128, 0, stream>>>(
        d_qkv_batch, d_ba_batch, d_dt_bias, d_ssm_a, d_state_32x128x128, d_out_batch, B);
}

__global__ void ssm_gated_rmsnorm_batch_kernel(const float * __restrict__ in_batch,
                                               const float * __restrict__ qkvz_batch,
                                               const float * __restrict__ norm_w,
                                               float * __restrict__ out_batch, float eps) {
    int hv = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const float *x = in_batch   + (size_t)t * Q4_SSM_INNER_DIM + hv * 128;
    const float *g = qkvz_batch + (size_t)t * 12288 + Q4_SSM_CONV_DIM + hv * 128;
    float       *y = out_batch  + (size_t)t * Q4_SSM_INNER_DIM + hv * 128;

    float v0 = x[lane + 0], v1 = x[lane + 32], v2 = x[lane + 64], v3 = x[lane + 96];
    float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    float inv = rsqrtf(__shfl_sync(0xFFFFFFFFU, ss, 0) / 128.0f + eps);
    y[lane +  0] = v0 * inv * norm_w[lane +  0] * dev_sigmoid(g[lane +  0]);
    y[lane + 32] = v1 * inv * norm_w[lane + 32] * dev_sigmoid(g[lane + 32]);
    y[lane + 64] = v2 * inv * norm_w[lane + 64] * dev_sigmoid(g[lane + 64]);
    y[lane + 96] = v3 * inv * norm_w[lane + 96] * dev_sigmoid(g[lane + 96]);
}

extern "C" void q4_cuda_ssm_gated_rmsnorm_batch(const float *d_in_batch, const float *d_qkvz_batch,
                                                const float *d_norm_w, float *d_out_batch,
                                                int B, float eps, cudaStream_t stream) {
    dim3 grid(Q4_SSM_N_V_HEADS, B);
    ssm_gated_rmsnorm_batch_kernel<<<grid, 32, 0, stream>>>(d_in_batch, d_qkvz_batch, d_norm_w, d_out_batch, eps);
}

__global__ void mtp_eh_prep_batch_kernel(const float * __restrict__ embd_batch,
                                         const float * __restrict__ h_batch,
                                         const float * __restrict__ enorm,
                                         const float * __restrict__ hnorm,
                                         float * __restrict__ eh_out_batch, float eps) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float *embd = embd_batch + (size_t)t * Q4_D_MODEL;
    const float *hc   = h_batch    + (size_t)t * Q4_HC_DIM + c * Q4_D_MODEL;
    const float *hg   = hnorm      + c * Q4_D_MODEL;
    float       *dst  = eh_out_batch + ((size_t)t * Q4_HC_COUNT + c) * (2 * Q4_D_MODEL);

    float sse = 0.0f, ssh = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) { sse = fmaf(embd[i], embd[i], sse); ssh = fmaf(hc[i], hc[i], ssh); }
    sse = warp_reduce_sum(sse); ssh = warp_reduce_sum(ssh);
    __shared__ float sm_e[8], sm_h[8], inv_e, inv_h;
    if ((tid & 31) == 0) { sm_e[tid >> 5] = sse; sm_h[tid >> 5] = ssh; }
    __syncthreads();
    if (tid < 32) {
        float ve = warp_reduce_sum((tid < 8) ? sm_e[tid] : 0.0f);
        float vh = warp_reduce_sum((tid < 8) ? sm_h[tid] : 0.0f);
        if (tid == 0) { inv_e = rsqrtf(ve / (float)Q4_D_MODEL + eps); inv_h = rsqrtf(vh / (float)Q4_D_MODEL + eps); }
    }
    __syncthreads();
    for (int i = tid; i < Q4_D_MODEL; i += 256) {
        dst[i]              = embd[i] * inv_e * enorm[i];
        dst[Q4_D_MODEL + i] = hc[i]   * inv_h * hg[i];
    }
}

extern "C" void q4_cuda_mtp_eh_prep_batch(const float *d_embd_batch, const float *d_h_batch,
                                          const float *d_enorm, const float *d_hnorm,
                                          float *d_eh_in_batch, int B, float eps, cudaStream_t stream) {
    dim3 grid(Q4_HC_COUNT, B);
    mtp_eh_prep_batch_kernel<<<grid, 256, 0, stream>>>(d_embd_batch, d_h_batch, d_enorm, d_hnorm, d_eh_in_batch, eps);
}

template <bool KV_INT8>
__global__ void attn_prep_rope_kv_batch_kernel(const float * __restrict__ qfull_batch,
                                               const float * __restrict__ k_batch,
                                               const float * __restrict__ v_batch,
                                               const float * __restrict__ q_norm,
                                               const float * __restrict__ k_norm,
                                               float * __restrict__ q_rot_batch,
                                               float * __restrict__ gate_batch,
                                               void * __restrict__ k_cache,
                                               void * __restrict__ v_cache,
                                               int pos0, float eps) {
    const int blk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int pos = pos0 + t;
    __shared__ float smem[8], s_vec[Q4_HEAD_DIM];

    if (blk < Q4_N_HEADS) {
        const float *q_src = qfull_batch + (size_t)t * 8192 + blk * 512;
        const float *g_src = q_src + Q4_HEAD_DIM;
        float       *q_dst = q_rot_batch + (size_t)t * 4096 + blk * Q4_HEAD_DIM;
        float       *g_dst = gate_batch  + (size_t)t * 4096 + blk * Q4_HEAD_DIM;

        float v = q_src[tid];
        g_dst[tid] = g_src[tid];
        float ss = warp_reduce_sum(v * v);
        if ((tid & 31) == 0) smem[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float tot = warp_reduce_sum((tid < 8) ? smem[tid] : 0.0f);
            if (tid == 0) smem[0] = rsqrtf(tot / (float)Q4_HEAD_DIM + eps);
        }
        __syncthreads();
        s_vec[tid] = v * smem[0] * q_norm[tid];
        __syncthreads();
        if (tid < 32) {
            float inv_freq = expf((float)(-2 * tid) * (16.11809565095832f / 64.0f));
            float ang = (float)pos * inv_freq, sn, cs;
            __sincosf(ang, &sn, &cs);
            float x0 = s_vec[tid], x1 = s_vec[tid + 32];
            q_dst[tid]      = x0 * cs - x1 * sn;
            q_dst[tid + 32] = x0 * sn + x1 * cs;
        } else if (tid >= 64) {
            q_dst[tid] = s_vec[tid];
        }
    } else {
        int hk = blk - Q4_N_HEADS;
        const float *k_src = k_batch + (size_t)t * 512 + hk * Q4_HEAD_DIM;
        const float *v_src = v_batch + (size_t)t * 512 + hk * Q4_HEAD_DIM;
        float vv = v_src[tid];
        float v  = k_src[tid];
        float ss = warp_reduce_sum(v * v);
        if ((tid & 31) == 0) smem[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float tot = warp_reduce_sum((tid < 8) ? smem[tid] : 0.0f);
            if (tid == 0) smem[0] = rsqrtf(tot / (float)Q4_HEAD_DIM + eps);
        }
        __syncthreads();
        s_vec[tid] = v * smem[0] * k_norm[tid];
        __syncthreads();
        if (tid < 32) {
            float inv_freq = expf((float)(-2 * tid) * (16.11809565095832f / 64.0f));
            float ang = (float)pos * inv_freq, sn, cs;
            __sincosf(ang, &sn, &cs);
            float x0 = s_vec[tid], x1 = s_vec[tid + 32];
            s_vec[tid]      = x0 * cs - x1 * sn;
            s_vec[tid + 32] = x0 * sn + x1 * cs;
        }
        __syncthreads();
        write_kv_vec<KV_INT8>(k_cache, v_cache, pos, hk, tid, s_vec[tid], vv);
    }
}

extern "C" void q4_cuda_attn_prep_rope_kv_batch(const float *d_qfull_batch, const float *d_k_batch,
                                                const float *d_v_batch,
                                                const float *d_q_norm, const float *d_k_norm,
                                                float *d_q_rot_batch, float *d_gate_batch,
                                                void *d_k_cache, void *d_v_cache,
                                                uint16_t kv_type, int pos0, int B, float eps, cudaStream_t stream) {
    dim3 grid(Q4_N_HEADS + Q4_N_KV_HEADS, B);
    if (kv_type == Q4_TYPE_Q8_0) {
        attn_prep_rope_kv_batch_kernel<true><<<grid, Q4_HEAD_DIM, 0, stream>>>(
            d_qfull_batch, d_k_batch, d_v_batch, d_q_norm, d_k_norm,
            d_q_rot_batch, d_gate_batch, d_k_cache, d_v_cache, pos0, eps);
    } else {
        attn_prep_rope_kv_batch_kernel<false><<<grid, Q4_HEAD_DIM, 0, stream>>>(
            d_qfull_batch, d_k_batch, d_v_batch, d_q_norm, d_k_norm,
            d_q_rot_batch, d_gate_batch, d_k_cache, d_v_cache, pos0, eps);
    }
}

/* Group-Shared Tiled Flash-GQA Attention for Prefill (B >= 4): FP16 or INT8 Q8_0 KV!
 * 1 block = 1 KV head x 2 query tokens x ALL 8 Q-heads (8 warps = 256 threads)
 * Shares K/V tiles [16][256] across 16 queries -> 16x less KV DRAM traffic & 32x fewer barriers! */
template <bool KV_INT8>
__global__ void gqa_prefill_flash_kernel(const float * __restrict__ q_batch,
                                         const void * __restrict__ k_cache,
                                         const void * __restrict__ v_cache,
                                         const float * __restrict__ gate_batch,
                                         float * __restrict__ out_batch,
                                         int pos0, int B) {
    __shared__ __align__(16) __half2 s_K[16][128];
    __shared__ __align__(16) __half2 s_V[16][128];

    const int hk      = blockIdx.x;
    const int t0      = blockIdx.y * 2;
    const int t1      = t0 + 1;
    const bool has_t1 = (t1 < B);
    const int warp_id = threadIdx.x >> 5; /* 0..7 -> Q-head within KV group */
    const int lane    = threadIdx.x & 31;
    const int hq      = hk * 8 + warp_id;
    const int max_seq = pos0 + (has_t1 ? t1 : t0) + 1;
    const float scale = rsqrtf((float)Q4_HEAD_DIM);

    const float2 *q0_ptr = (const float2 *)(q_batch + (size_t)t0 * 4096 + hq * Q4_HEAD_DIM);
    float2 q0[4], acc0[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        q0[i]   = q0_ptr[lane + i * 32];
        acc0[i] = make_float2(0.0f, 0.0f);
    }
    float m0 = -1.0e30f, l0 = 0.0f;

    float2 q1[4], acc1[4];
    float m1 = -1.0e30f, l1 = 0.0f;
    if (has_t1) {
        const float2 *q1_ptr = (const float2 *)(q_batch + (size_t)t1 * 4096 + hq * Q4_HEAD_DIM);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            q1[i]   = q1_ptr[lane + i * 32];
            acc1[i] = make_float2(0.0f, 0.0f);
        }
    }

    for (int p0 = 0; p0 < max_seq; p0 += 16) {
        int n_p = (max_seq - p0 < 16) ? (max_seq - p0) : 16;
        load_kv_tile16<KV_INT8>(k_cache, v_cache, s_K, s_V, hk, p0, n_p, warp_id, lane);
        __syncthreads();

        int k = 0;
        if (p0 + n_p - 1 <= pos0) {
            for (; k + 3 < n_p; k += 4) {
                float ds0[4], ds1[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    float2 kv0 = __half22float2(s_K[k + j][lane +  0]);
                    float2 kv1 = __half22float2(s_K[k + j][lane + 32]);
                    float2 kv2 = __half22float2(s_K[k + j][lane + 64]);
                    float2 kv3 = __half22float2(s_K[k + j][lane + 96]);
                    ds0[j] = fmaf(q0[0].x, kv0.x, fmaf(q0[0].y, kv0.y,
                             fmaf(q0[1].x, kv1.x, fmaf(q0[1].y, kv1.y,
                             fmaf(q0[2].x, kv2.x, fmaf(q0[2].y, kv2.y,
                             fmaf(q0[3].x, kv3.x, q0[3].y * kv3.y)))))));
                    if (has_t1) {
                        ds1[j] = fmaf(q1[0].x, kv0.x, fmaf(q1[0].y, kv0.y,
                                 fmaf(q1[1].x, kv1.x, fmaf(q1[1].y, kv1.y,
                                 fmaf(q1[2].x, kv2.x, fmaf(q1[2].y, kv2.y,
                                 fmaf(q1[3].x, kv3.x, q1[3].y * kv3.y)))))));
                    }
                }
                float qs0 = warp_reduce_sum_4(ds0[0], ds0[1], ds0[2], ds0[3], lane);
                float sc0 = (lane < 4) ? (qs0 * scale) : -1.0e30f;
                float mt0 = fmaxf(sc0, __shfl_xor_sync(0xFFFFFFFFU, sc0, 1));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFU, mt0, 2));
                float mn0 = fmaxf(m0, __shfl_sync(0xFFFFFFFFU, mt0, 0));
                float eb0 = (lane < 4) ? expf(sc0 - mn0) : ((lane == 4) ? expf(m0 - mn0) : 0.0f);
                float w00 = __shfl_sync(0xFFFFFFFFU, eb0, 0), w01 = __shfl_sync(0xFFFFFFFFU, eb0, 1);
                float w02 = __shfl_sync(0xFFFFFFFFU, eb0, 2), w03 = __shfl_sync(0xFFFFFFFFU, eb0, 3);
                float a0  = __shfl_sync(0xFFFFFFFFU, eb0, 4);
                m0 = mn0;
                if (lane == 0) l0 = l0 * a0 + (w00 + w01 + w02 + w03);

                float w10 = 0.0f, w11 = 0.0f, w12 = 0.0f, w13 = 0.0f, a1 = 1.0f;
                if (has_t1) {
                    float qs1 = warp_reduce_sum_4(ds1[0], ds1[1], ds1[2], ds1[3], lane);
                    float sc1 = (lane < 4) ? (qs1 * scale) : -1.0e30f;
                    float mt1 = fmaxf(sc1, __shfl_xor_sync(0xFFFFFFFFU, sc1, 1));
                    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFU, mt1, 2));
                    float mn1 = fmaxf(m1, __shfl_sync(0xFFFFFFFFU, mt1, 0));
                    float eb1 = (lane < 4) ? expf(sc1 - mn1) : ((lane == 4) ? expf(m1 - mn1) : 0.0f);
                    w10 = __shfl_sync(0xFFFFFFFFU, eb1, 0); w11 = __shfl_sync(0xFFFFFFFFU, eb1, 1);
                    w12 = __shfl_sync(0xFFFFFFFFU, eb1, 2); w13 = __shfl_sync(0xFFFFFFFFU, eb1, 3);
                    a1  = __shfl_sync(0xFFFFFFFFU, eb1, 4);
                    m1 = mn1;
                    if (lane == 0) l1 = l1 * a1 + (w10 + w11 + w12 + w13);
                }

                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    acc0[i].x *= a0; acc0[i].y *= a0;
                    if (has_t1) { acc1[i].x *= a1; acc1[i].y *= a1; }
                }
                float ws0[4] = { w00, w01, w02, w03 };
                float ws1[4] = { w10, w11, w12, w13 };
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    float wa = ws0[j], wb = ws1[j];
                    float2 vv0 = __half22float2(s_V[k + j][lane +  0]);
                    float2 vv1 = __half22float2(s_V[k + j][lane + 32]);
                    float2 vv2 = __half22float2(s_V[k + j][lane + 64]);
                    float2 vv3 = __half22float2(s_V[k + j][lane + 96]);
                    acc0[0].x = fmaf(wa, vv0.x, acc0[0].x); acc0[0].y = fmaf(wa, vv0.y, acc0[0].y);
                    acc0[1].x = fmaf(wa, vv1.x, acc0[1].x); acc0[1].y = fmaf(wa, vv1.y, acc0[1].y);
                    acc0[2].x = fmaf(wa, vv2.x, acc0[2].x); acc0[2].y = fmaf(wa, vv2.y, acc0[2].y);
                    acc0[3].x = fmaf(wa, vv3.x, acc0[3].x); acc0[3].y = fmaf(wa, vv3.y, acc0[3].y);
                    if (has_t1) {
                        acc1[0].x = fmaf(wb, vv0.x, acc1[0].x); acc1[0].y = fmaf(wb, vv0.y, acc1[0].y);
                        acc1[1].x = fmaf(wb, vv1.x, acc1[1].x); acc1[1].y = fmaf(wb, vv1.y, acc1[1].y);
                        acc1[2].x = fmaf(wb, vv2.x, acc1[2].x); acc1[2].y = fmaf(wb, vv2.y, acc1[2].y);
                        acc1[3].x = fmaf(wb, vv3.x, acc1[3].x); acc1[3].y = fmaf(wb, vv3.y, acc1[3].y);
                    }
                }
            }
        }
        for (; k < n_p; k++) {
            int p = p0 + k;
            float2 kv0 = __half22float2(s_K[k][lane +  0]);
            float2 kv1 = __half22float2(s_K[k][lane + 32]);
            float2 kv2 = __half22float2(s_K[k][lane + 64]);
            float2 kv3 = __half22float2(s_K[k][lane + 96]);

            float a0 = 1.0f, b0 = 0.0f, a1 = 1.0f, b1 = 0.0f;
            bool act0 = (p <= pos0 + t0);
            bool act1 = (has_t1 && p <= pos0 + t1);
            if (act0) {
                float d0 = fmaf(q0[0].x, kv0.x, fmaf(q0[0].y, kv0.y,
                           fmaf(q0[1].x, kv1.x, fmaf(q0[1].y, kv1.y,
                           fmaf(q0[2].x, kv2.x, fmaf(q0[2].y, kv2.y,
                           fmaf(q0[3].x, kv3.x, q0[3].y * kv3.y)))))));
                online_softmax_step_scalar(d0, scale, lane, m0, l0, a0, b0);
                m0 = __shfl_sync(0xFFFFFFFFU, m0, 0);
            }
            if (act1) {
                float d1 = fmaf(q1[0].x, kv0.x, fmaf(q1[0].y, kv0.y,
                           fmaf(q1[1].x, kv1.x, fmaf(q1[1].y, kv1.y,
                           fmaf(q1[2].x, kv2.x, fmaf(q1[2].y, kv2.y,
                           fmaf(q1[3].x, kv3.x, q1[3].y * kv3.y)))))));
                online_softmax_step_scalar(d1, scale, lane, m1, l1, a1, b1);
                m1 = __shfl_sync(0xFFFFFFFFU, m1, 0);
            }

            float2 vv0 = __half22float2(s_V[k][lane +  0]);
            float2 vv1 = __half22float2(s_V[k][lane + 32]);
            float2 vv2 = __half22float2(s_V[k][lane + 64]);
            float2 vv3 = __half22float2(s_V[k][lane + 96]);

            if (act0) {
                acc0[0].x = fmaf(b0, vv0.x, acc0[0].x * a0); acc0[0].y = fmaf(b0, vv0.y, acc0[0].y * a0);
                acc0[1].x = fmaf(b0, vv1.x, acc0[1].x * a0); acc0[1].y = fmaf(b0, vv1.y, acc0[1].y * a0);
                acc0[2].x = fmaf(b0, vv2.x, acc0[2].x * a0); acc0[2].y = fmaf(b0, vv2.y, acc0[2].y * a0);
                acc0[3].x = fmaf(b0, vv3.x, acc0[3].x * a0); acc0[3].y = fmaf(b0, vv3.y, acc0[3].y * a0);
            }
            if (act1) {
                acc1[0].x = fmaf(b1, vv0.x, acc1[0].x * a1); acc1[0].y = fmaf(b1, vv0.y, acc1[0].y * a1);
                acc1[1].x = fmaf(b1, vv1.x, acc1[1].x * a1); acc1[1].y = fmaf(b1, vv1.y, acc1[1].y * a1);
                acc1[2].x = fmaf(b1, vv2.x, acc1[2].x * a1); acc1[2].y = fmaf(b1, vv2.y, acc1[2].y * a1);
                acc1[3].x = fmaf(b1, vv3.x, acc1[3].x * a1); acc1[3].y = fmaf(b1, vv3.y, acc1[3].y * a1);
            }
        }
        __syncthreads();
    }

    float inv0 = 1.0f / __shfl_sync(0xFFFFFFFFU, l0, 0);
    const float2 *g0_ptr = (const float2 *)(gate_batch + (size_t)t0 * 4096 + hq * Q4_HEAD_DIM);
    float2       *o0_ptr = (float2 *)(out_batch + (size_t)t0 * 4096 + hq * Q4_HEAD_DIM);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float2 g = g0_ptr[lane + i * 32];
        o0_ptr[lane + i * 32] = make_float2(acc0[i].x * inv0 * dev_sigmoid(g.x),
                                            acc0[i].y * inv0 * dev_sigmoid(g.y));
    }
    if (has_t1) {
        float inv1 = 1.0f / __shfl_sync(0xFFFFFFFFU, l1, 0);
        const float2 *g1_ptr = (const float2 *)(gate_batch + (size_t)t1 * 4096 + hq * Q4_HEAD_DIM);
        float2       *o1_ptr = (float2 *)(out_batch + (size_t)t1 * 4096 + hq * Q4_HEAD_DIM);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 g = g1_ptr[lane + i * 32];
            o1_ptr[lane + i * 32] = make_float2(acc1[i].x * inv1 * dev_sigmoid(g.x),
                                                acc1[i].y * inv1 * dev_sigmoid(g.y));
        }
    }
}

extern "C" void q4_cuda_gqa_decode_gated_batch(const float *d_q_batch, const void *d_k_cache,
                                               const void *d_v_cache, uint16_t kv_type,
                                               const float *d_gate_batch, float *d_out_batch,
                                               float *d_split_buf, int pos0, int B, cudaStream_t stream) {
    if (B <= 0) return;
    if (B == 1) {
        q4_cuda_gqa_decode_gated(d_q_batch, d_k_cache, d_v_cache, kv_type, d_gate_batch, d_out_batch, d_split_buf, pos0 + 1, stream);
        return;
    }
    const bool q8 = (kv_type == Q4_TYPE_Q8_0);
    if (B >= 4) {
        dim3 grid(Q4_N_KV_HEADS, (B + 1) / 2);
        if (q8) {
            gqa_prefill_flash_kernel<true><<<grid, 256, 0, stream>>>(
                d_q_batch, d_k_cache, d_v_cache, d_gate_batch, d_out_batch, pos0, B);
        } else {
            gqa_prefill_flash_kernel<false><<<grid, 256, 0, stream>>>(
                d_q_batch, d_k_cache, d_v_cache, d_gate_batch, d_out_batch, pos0, B);
        }
        return;
    }
    int stride = 1, n_splits = 1;
    compute_kv_split_params(pos0 + B, d_split_buf, &stride, &n_splits);
    dim3 grid(Q4_N_KV_HEADS, n_splits);
    if (B == 2) {
        if (q8) gqa_decode_splitk_b2_kernel<true> <<<grid, 256, 0, stream>>>(d_q_batch, d_k_cache, d_v_cache, d_gate_batch, d_out_batch, d_split_buf, pos0, stride, n_splits);
        else    gqa_decode_splitk_b2_kernel<false><<<grid, 256, 0, stream>>>(d_q_batch, d_k_cache, d_v_cache, d_gate_batch, d_out_batch, d_split_buf, pos0, stride, n_splits);
    } else {
        if (q8) gqa_decode_splitk_b3_kernel<true> <<<grid, 256, 0, stream>>>(d_q_batch, d_k_cache, d_v_cache, d_gate_batch, d_out_batch, d_split_buf, pos0, stride, n_splits);
        else    gqa_decode_splitk_b3_kernel<false><<<grid, 256, 0, stream>>>(d_q_batch, d_k_cache, d_v_cache, d_gate_batch, d_out_batch, d_split_buf, pos0, stride, n_splits);
    }
    if (n_splits > 1) {
        gqa_splitk_reduce_kernel<<<dim3(Q4_N_HEADS, B), 256, 0, stream>>>(d_split_buf, d_gate_batch, d_out_batch, n_splits);
    }
}

__global__ void router_top8_batch_kernel(const float * __restrict__ logits_batch,
                                         int32_t * __restrict__ top8_ids_batch,
                                         float * __restrict__ top8_w_batch) {
    int t = blockIdx.x, tid = threadIdx.x;
    const float *logits = logits_batch + (size_t)t * Q4_N_EXPERTS;
    int32_t *out_ids    = top8_ids_batch + (size_t)t * Q4_N_EXPERTS_USED;
    float   *out_w      = top8_w_batch   + (size_t)t * Q4_N_EXPERTS_USED;

    __shared__ float probs[256], smem[8];
    float v = logits[tid];
    float mx = warp_reduce_max(v);
    if ((tid & 31) == 0) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = warp_reduce_max((tid < 8) ? smem[tid] : -1.0e30f);
        if (tid == 0) smem[0] = m;
    }
    __syncthreads();
    float ex = expf(v - smem[0]);
    float sm = warp_reduce_sum(ex);
    if ((tid & 31) == 0) smem[tid >> 5] = sm;
    __syncthreads();
    if (tid < 32) {
        float s = warp_reduce_sum((tid < 8) ? smem[tid] : 0.0f);
        if (tid == 0) smem[0] = 1.0f / s;
    }
    __syncthreads();
    probs[tid] = ex * smem[0];
    __syncthreads();

    if (tid == 0) {
        int32_t ids[8]; float ws[8], wsum = 0.0f;
        for (int k = 0; k < Q4_N_EXPERTS_USED; k++) {
            float bp = -1.0f; int be = 0;
            for (int e = 0; e < Q4_N_EXPERTS; e++) if (probs[e] > bp) { bp = probs[e]; be = e; }
            ids[k] = be; ws[k] = bp; wsum += bp; probs[be] = -2.0f;
        }
        float denom = fmaxf(wsum, 6.103515625e-5f);
        for (int k = 0; k < Q4_N_EXPERTS_USED; k++) { out_ids[k] = ids[k]; out_w[k] = ws[k] / denom; }
    }
}

extern "C" void q4_cuda_router_top8_batch(const float *d_logits_batch, int32_t *d_top8_ids_batch,
                                          float *d_top8_weights_batch, int B, cudaStream_t stream) {
    router_top8_batch_kernel<<<B, 256, 0, stream>>>(d_logits_batch, d_top8_ids_batch, d_top8_weights_batch);
}

__global__ void shexp_gate_batch_kernel(const float * __restrict__ w,
                                        const float * __restrict__ x_batch,
                                        float * __restrict__ out_batch) {
    int t = blockIdx.x, tid = threadIdx.x;
    const float *x = x_batch + (size_t)t * Q4_D_MODEL;
    float acc = 0.0f;
    for (int i = tid; i < Q4_D_MODEL; i += 256) acc = fmaf(w[i], x[i], acc);
    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = warp_reduce_sum((tid < 8) ? smem[tid] : 0.0f);
        if (tid == 0) out_batch[t] = dev_sigmoid(v);
    }
}

extern "C" void q4_cuda_shexp_gate_batch(const float *d_w, const float *d_x_batch,
                                         float *d_gate_out_batch, int B, cudaStream_t stream) {
    shexp_gate_batch_kernel<<<B, 256, 0, stream>>>(d_w, d_x_batch, d_gate_out_batch);
}

/* ============================================================================
 * 8. Numerical Sanity / NaN / Inf / L2 Norm Diagnostics
 * ============================================================================ */

extern "C" void q4_cuda_vec_stats(const float *d_x, int n, float *h_l2, float *h_min, float *h_max,
                                  int *h_nan_cnt, int *h_inf_cnt) {
    float *tmp = (float *)malloc((size_t)n * sizeof(float));
    cudaDeviceSynchronize();
    cudaMemcpy(tmp, d_x, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
    double ss = 0.0;
    float mn = 1e30f, mx = -1e30f;
    int nans = 0, infs = 0;
    for (int i = 0; i < n; i++) {
        float v = tmp[i];
        if (isnan(v)) { nans++; continue; }
        if (isinf(v)) { infs++; continue; }
        ss += (double)v * (double)v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    free(tmp);
    if (h_l2)      *h_l2      = (float)sqrt(ss);
    if (h_min)     *h_min     = mn;
    if (h_max)     *h_max     = mx;
    if (h_nan_cnt) *h_nan_cnt = nans;
    if (h_inf_cnt) *h_inf_cnt = infs;
}

