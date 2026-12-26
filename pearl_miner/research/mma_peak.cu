// Register-only tensor-core throughput: every warp issues independent mma.sync m16n8k32 with constant
// operands, plus the step shape of the mining kernels (40 accumulating MMAs, shared-memory loads of the
// next operands, one barrier). Prints TMAC/s and MAC per clock per SM (clock64 against GPU time).
// Build: nvcc -O3 -gencode=arch=compute_120a,code=sm_120a mma_peak.cu -o mma_peak
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

constexpr int ACC = 12;

template <int KIND>
__device__ __forceinline__ void mma(uint32_t *c, const uint32_t *a, const uint32_t *b) {
  if constexpr (KIND == 0)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(*(float *)&c[0]), "+f"(*(float *)&c[1]), "+f"(*(float *)&c[2]), "+f"(*(float *)&c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int KIND>
__global__ void peak(int iters, uint32_t seed, uint32_t *sink, unsigned long long *cycles) {
  uint32_t a[4], b[2], c[ACC][4];
  for (int i = 0; i < 4; ++i) a[i] = seed * (threadIdx.x + i + 1);
  b[0] = seed + threadIdx.x;
  b[1] = seed ^ threadIdx.x;
#pragma unroll
  for (int i = 0; i < ACC; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) c[i][j] = 0;
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < ACC; ++i) mma<KIND>(c[i], a, b);
  }
  const long long t1 = clock64();
  uint32_t x = 0;
  for (int i = 0; i < ACC; ++i)
    for (int j = 0; j < 4; ++j) x ^= c[i][j];
  if (x == 0x12345678u) sink[0] = x;
  if (threadIdx.x == 0 && blockIdx.x == 0) cycles[0] = t1 - t0;
}

template <int KIND>
static void run(const char *name, int warps) {
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  uint32_t *sink;
  unsigned long long *cyc;
  cudaMalloc(&sink, 4);
  cudaMallocManaged(&cyc, 8);
  const int iters = 200000;
  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);
  peak<KIND><<<sms, warps * 32>>>(iters, 3u, sink, cyc);
  cudaEventRecord(s);
  peak<KIND><<<sms, warps * 32>>>(iters, 5u, sink, cyc);
  cudaEventRecord(e);
  cudaEventSynchronize(e);
  float ms = 0;
  cudaEventElapsedTime(&ms, s, e);
  const double macs = double(sms) * warps * iters * ACC * 16 * 8 * 32;
  const double mhz = double(cyc[0]) / (ms * 1e3);
  printf("%-12s warps/SM=%2d  %7.1f TMAC/s  %6.0f MHz  %6.0f MAC/clk/SM\n", name, warps, macs / ms / 1e9, mhz, macs / (double(cyc[0]) * sms));
  cudaFree(sink);
  cudaFree(cyc);
}

// The f780 step shape: 5 x 8 accumulators per warp. BAR: barrier after every step. LDS: the operands of
// the next step are loaded from shared memory between the MMAs (the register double buffer of f780).
template <int KIND, bool BAR, bool LDS>
__global__ void step_shape(int iters, uint32_t seed, uint32_t *sink, unsigned long long *cycles) {
  __shared__ uint32_t sm[2][13 * 32 * 4];
  for (int i = threadIdx.x; i < 2 * 13 * 32 * 4; i += blockDim.x) ((uint32_t *)sm)[i] = seed * i;
  __syncthreads();
  const int lane = threadIdx.x & 31;
  uint32_t a[2][5][4], b[2][8][2], c[5][8][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < 5; ++i)
#pragma unroll
      for (int r = 0; r < 4; ++r) a[h][i][r] = seed + i + r + h + lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) b[h][j][0] = seed + j, b[h][j][1] = seed - j - h;
  }
#pragma unroll
  for (int i = 0; i < 5; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) c[i][j][r] = 0;
  auto ld = [&](int h, int x, uint32_t *r) {
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(sm[h] + x * 128 + lane * 4)) : "memory");
  };
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; it += 2) {
    auto step = [&]<int H>() {
#pragma unroll
      for (int pp = 0; pp < 40; ++pp) {
        const int j = pp / 5, i = pp % 5;
        mma<KIND>(c[i][j], a[H][i], b[H][j]);
        if (LDS) {
          if (pp % 4 == 1 && pp / 4 < 5) ld(H ^ 1, pp / 4, a[H ^ 1][pp / 4]);
          if (pp % 4 == 3 && pp / 4 >= 2 && pp / 4 < 6) {
            uint32_t r[4];
            const int jp = pp / 4 - 2;
            ld(H ^ 1, 5 + jp, r);
            b[H ^ 1][2 * jp][0] = r[0], b[H ^ 1][2 * jp][1] = r[1], b[H ^ 1][2 * jp + 1][0] = r[2], b[H ^ 1][2 * jp + 1][1] = r[3];
          }
        }
      }
      if (BAR) __syncthreads();
    };
    step.template operator()<0>();
    step.template operator()<1>();
  }
  const long long t1 = clock64();
  uint32_t x = 0;
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 8; ++j)
      for (int r = 0; r < 4; ++r) x ^= c[i][j][r];
  if (x == 0x12345678u) sink[0] = x;
  if (threadIdx.x == 0 && blockIdx.x == 0) cycles[0] = t1 - t0;
}

template <int KIND, bool BAR, bool LDS>
static void run_step(const char *name, int warps) {
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  uint32_t *sink;
  unsigned long long *cyc;
  cudaMalloc(&sink, 4);
  cudaMallocManaged(&cyc, 8);
  const int iters = 40000;
  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);
  step_shape<KIND, BAR, LDS><<<sms, warps * 32>>>(iters, 3u, sink, cyc);
  cudaEventRecord(s);
  step_shape<KIND, BAR, LDS><<<sms, warps * 32>>>(iters, 5u, sink, cyc);
  cudaEventRecord(e);
  cudaEventSynchronize(e);
  float ms = 0;
  cudaEventElapsedTime(&ms, s, e);
  const double macs = double(sms) * warps * iters * 40 * 4096;
  printf("%-18s warps/SM=%2d  %7.1f TMAC/s  %6.0f MHz  %6.0f MAC/clk/SM\n", name, warps, macs / ms / 1e9, double(cyc[0]) / (ms * 1e3),
         macs / (double(cyc[0]) * sms));
  cudaFree(sink);
  cudaFree(cyc);
}

int main() {
  run_step<1, false, false>("fp8 5x8", 8);
  run_step<1, true, true>("fp8 5x8 lds bar", 8);
  run_step<0, false, false>("int8 5x8", 8);
  run_step<0, true, true>("int8 5x8 lds bar", 8);
  for (int warps : {4, 8, 16}) {
    run<0>("int8 (v3)", warps);
    run<1>("fp8 e4m3", warps);
  }
  return 0;
}
