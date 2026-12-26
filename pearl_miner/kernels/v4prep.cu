// SPDX-License-Identifier: ISC
// V4 operand preparation on the GPU: B200 noisy quantization with unit BF16 scales, bit for bit what
// zk-pow v4/api/cpu_b.rs prepare_rows produces for B' (the mid half of the peel is not needed to mine).
// pm_v4_lines draws the E lines. noise[r][c] = <E line r, F line c> from one mma.sync m16n8k32 e4m3 atom (the verifier's definition of the
// B200 noise atom); mixed = fma(beta, noise, alpha * code); E4M3 round-to-nearest-even; strip rewrite.
#ifdef _WIN32
#define PM_API extern "C" __declspec(dllexport)
#else
#define PM_API extern "C"
#endif
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include "blake3_keyed.cuh"

namespace v4prep {
constexpr int COLS = 256, NT = 256;

struct Params {
  const int8_t *codes;   // (rows, K)
  const uint32_t *e;     // (rows, 32) e4m3 bytes: row lines
  const uint32_t *f;     // (K, 32) e4m3 bytes: column lines
  const float *alpha, *beta;
  const uint32_t *strip; // bound | code << 8, per row
  uint8_t *out;          // (rows, K) e4m3
  int rows, K;
};

__device__ __forceinline__ void mma(float *c, const uint32_t *a, const uint32_t *b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// cpu_b::e4m3_bits.
__device__ __forceinline__ uint32_t e4m3(float f) {
  f = fmaxf(-448.f, fminf(448.f, f));
  const uint32_t s = __float_as_uint(f), sign = s & 0x80000000u, bits = s ^ sign;
  uint32_t mag;
  if (bits < (121u << 23)) mag = __float_as_uint(__uint_as_float(bits) + __uint_as_float(141u << 23)) - (141u << 23);
  else mag = (bits + (((7u - 127u) << 23) + 0x7FFFFu) + ((bits >> 20) & 1u)) >> 20;
  return (mag | (sign >> 24)) & 0xFFu;
}

__device__ __forceinline__ uint32_t quant(float mixed, float coin_src, uint32_t strip) {
  uint32_t q = e4m3(mixed);
  const bool coin = ((__float_as_uint(coin_src) >> 8) & 0x7Fu) < 112u;
  if (coin && (q & 0x7Fu) < (strip & 0xFFu)) q = (q & 0x87u) | (strip >> 8);
  return q;
}

__global__ __launch_bounds__(NT) void kernel(const __grid_constant__ Params p) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int unit = blockIdx.x * (NT / 32) + warp, units_per_block_rows = p.K / COLS;
  const int units = (p.rows / 16) * units_per_block_rows;
  if (unit >= units) return;
  const int r0 = (unit / units_per_block_rows) * 16, c_base = (unit % units_per_block_rows) * COLS;
  const int rA = r0 + g, rB = r0 + g + 8;
  uint32_t a[4] = {p.e[rA * 8 + t], p.e[rB * 8 + t], p.e[rA * 8 + 4 + t], p.e[rB * 8 + 4 + t]};
  const float alA = p.alpha[rA], alB = p.alpha[rB], beA = p.beta[rA], beB = p.beta[rB];
  const uint32_t stA = p.strip[rA], stB = p.strip[rB];
  for (int c0 = c_base; c0 < c_base + COLS; c0 += 8) {
    const uint32_t b[2] = {p.f[(c0 + g) * 8 + t], p.f[(c0 + g) * 8 + 4 + t]};
    float n[4] = {0.f, 0.f, 0.f, 0.f};
    mma(n, a, b);
    const int col = c0 + 2 * t;
    const uint16_t ca = *(const uint16_t *)(p.codes + size_t(rA) * p.K + col);
    const uint16_t cb = *(const uint16_t *)(p.codes + size_t(rB) * p.K + col);
    const float m0 = fmaf(beA, n[0], alA * float(int8_t(ca & 0xFF)));
    const float m1 = fmaf(beA, n[1], alA * float(int8_t(ca >> 8)));
    const float m2 = fmaf(beB, n[2], alB * float(int8_t(cb & 0xFF)));
    const float m3 = fmaf(beB, n[3], alB * float(int8_t(cb >> 8)));
    // The strip coin of a 4-column group comes from the group's first column: lane with even t.
    const float coinA = __shfl_sync(0xffffffffu, m0, lane & ~1);
    const float coinB = __shfl_sync(0xffffffffu, m2, lane & ~1);
    const uint32_t qa = quant(m0, coinA, stA) | (quant(m1, coinA, stA) << 8);
    const uint32_t qb = quant(m2, coinB, stB) | (quant(m3, coinB, stB) << 8);
    *(uint16_t *)(p.out + size_t(rA) * p.K + col) = uint16_t(qa);
    *(uint16_t *)(p.out + size_t(rB) * p.K + col) = uint16_t(qb);
  }
}

struct LineParams {
  uint32_t key[8];       // noise-line subkey of the seed
  uint32_t side, factor;
  const uint8_t *table;  // 256 E4M3 entries per BF16 value of the line norm, from table_base
  uint32_t table_base;
  uint32_t *out;         // (rows, 32) e4m3 bytes
  int rows;
};

// zk-pow v4/api/noise.rs sample_line: 32 XOF bytes of the line address, renormalized through the table.
__global__ __launch_bounds__(NT) void lines(const __grid_constant__ LineParams p) {
  for (int row = blockIdx.x * NT + threadIdx.x; row < p.rows; row += gridDim.x * NT) {
    uint32_t m[16] = {p.side | (p.factor << 8) | (uint32_t(row) << 16), uint32_t(row) >> 16}, x[8];
    blake3_keyed64(p.key, m, x);
    uint32_t sumsq = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const uint32_t mag = ((x[i >> 2] >> (8 * (i & 3))) & 0x7Fu) + 1u;
      sumsq += mag * mag;
    }
    const uint32_t scaled = sumsq * 1024u;
    uint32_t norm = uint32_t(sqrtf(float(scaled)));
    while (norm * norm > scaled) --norm;
    while ((norm + 1) * (norm + 1) <= scaled) ++norm;
    const uint32_t bits = __float_as_uint(float(norm));
    const uint8_t *entry = p.table + size_t(((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16) - p.table_base) * 256;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      uint32_t o = 0;
#pragma unroll
      for (int b = 0; b < 4; ++b) o |= uint32_t(entry[(x[w] >> (8 * b)) & 0xFFu]) << (8 * b);
      p.out[size_t(row) * 8 + w] = o;
    }
  }
}
}  // namespace v4prep

PM_API int pm_v4_lines(const void *key, int side, int factor, const void *table, int table_base, void *out, int rows, void *stream) {
  using namespace v4prep;
  if (rows <= 0) return cudaErrorInvalidValue;
  LineParams p{};
  memcpy(p.key, key, 32);
  p.side = side; p.factor = factor; p.table = (const uint8_t *)table; p.table_base = table_base; p.out = (uint32_t *)out; p.rows = rows;
  lines<<<(rows + NT - 1) / NT, NT, 0, (cudaStream_t)stream>>>(p);
  return cudaGetLastError();
}

PM_API int pm_v4_prep(const void *codes, const void *e, const void *f, const void *alpha, const void *beta, const void *strip,
                      void *out, int rows, int K, void *stream) {
  using namespace v4prep;
  if (rows <= 0 || rows % 16 || K % COLS) return cudaErrorInvalidValue;
  Params p{(const int8_t *)codes, (const uint32_t *)e, (const uint32_t *)f, (const float *)alpha, (const float *)beta,
           (const uint32_t *)strip, (uint8_t *)out, rows, K};
  const int units = (rows / 16) * (K / COLS), grid = (units + NT / 32 - 1) / (NT / 32);
  kernel<<<grid, NT, 0, (cudaStream_t)stream>>>(p);
  return cudaGetLastError();
}
