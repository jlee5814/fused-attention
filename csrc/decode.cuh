#pragma once
#include <torch/extension.h>
#include <cstdlib>
#include <cuda_bf16.h>
#include "common.cuh"

// Split-KV decode path (S_q == 1). Memory-bound, ~1 FLOP/byte.
__global__ void decode_partials_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ m_out,
    float* __restrict__ l_out,
    float* __restrict__ acc_out,
    int H, int Skv, int d, int num_splits) {
    
    const int bh    = blockIdx.x;
    const int split = blockIdx.y;
    const int lane  = threadIdx.x;

    const int chunk = (Skv + num_splits - 1) / num_splits;
    const int lo    = split * chunk;
    const int hi    = min(lo + chunk, Skv);

    const int dpl = d / 32;
    const __nv_bfloat16* qx = q + (size_t)bh * d;
    float qreg[4];

#pragma unroll
    for (int r = 0; r < dpl; ++r)
      qreg[r] = __bfloat162float(qx[lane + r * 32]);

    // Phase A
    const __nv_bfloat16* kx = k + (size_t)bh * Skv * d;
    const __nv_bfloat16* vx = v + (size_t)bh * Skv * d;

    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int j = lo; j < hi; ++j) {
      const __nv_bfloat16* kj = kx + (size_t)j * d;
      const __nv_bfloat16* vj = vx + (size_t)j * d;
    
      float part = 0.f;

#pragma unroll
      for (int r = 0; r < dpl; ++r)
        part += qreg[r] * __bfloat162float(kj[lane + r * 32]);
      float s = warp_reduce_sum(part) * rsqrtf((float)d);

      float m_new = fmaxf(m, s);
      float alpha = expf(m - m_new);
      float p     = expf(s - m_new);
      l = l * alpha + p;

#pragma unroll
      for (int r = 0; r < dpl; ++r)
        acc[r] = acc[r] * alpha + p * __bfloat162float(vj[lane + r * 32]);
      m = m_new;
    }

    const int slot = bh * num_splits + split;

    if (lane == 0) { m_out[slot] = m; l_out[slot] = l; }
    float* acc_slot = acc_out + (size_t)slot * d;

#pragma unroll
    for (int r = 0; r < dpl; ++r)
      acc_slot[lane + r * 32] = acc[r];

}

// decode_partials_kernel with U keys per loop pass. The one key loop above waits on
// memory twice per key: K, then V. This one issues the K and V loads of U keys before
// it uses any of them, so their waits overlap, then updates the softmax once for the
// group: m_new is the maximum over the old m and the U new scores, and the running
// sums are rescaled once by alpha. Selected with DECODE_UNROLL (see decode_unroll).
// DPL, the elements each lane owns (d / 32), is a template parameter so every loop
// has a constant trip count and kval, vval and acc can live in registers.
// STUB = true is build B (docs/kv4-decode.md): the same loads and scores with the
// softmax removed. A key's weight is its score, nothing is rescaled and m stays 0, so
// decode_combine_kernel scales every split by expf(0) = 1. Its output is not attention.
template <int U, int DPL, bool STUB>
__global__ void decode_partials_unrolled_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ m_out,
    float* __restrict__ l_out,
    float* __restrict__ acc_out,
    int H, int Skv, int d, int num_splits) {

    const int bh    = blockIdx.x;
    const int split = blockIdx.y;
    const int lane  = threadIdx.x;

    const int chunk = (Skv + num_splits - 1) / num_splits;
    const int lo    = split * chunk;
    const int hi    = min(lo + chunk, Skv);

    const float inv_sqrt_d = rsqrtf((float)d);
    const __nv_bfloat16* qx = q + (size_t)bh * d;
    float qreg[DPL];

#pragma unroll
    for (int r = 0; r < DPL; ++r)
      qreg[r] = __bfloat162float(qx[lane + r * 32]);

    const __nv_bfloat16* kx = k + (size_t)bh * Skv * d;
    const __nv_bfloat16* vx = v + (size_t)bh * Skv * d;

    float m = STUB ? 0.f : -INFINITY, l = 0.f, acc[DPL];
#pragma unroll
    for (int r = 0; r < DPL; ++r)
      acc[r] = 0.f;

    int j = lo;
    for (; j + U <= hi; j += U) {
      // 1. Every load of the group, before anything reads one.
      float kval[U][DPL], vval[U][DPL];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const __nv_bfloat16* kj = kx + (size_t)(j + u) * d;
        const __nv_bfloat16* vj = vx + (size_t)(j + u) * d;
#pragma unroll
        for (int r = 0; r < DPL; ++r) {
          kval[u][r] = __bfloat162float(kj[lane + r * 32]);
          vval[u][r] = __bfloat162float(vj[lane + r * 32]);
        }
      }

      // 2. U scores.
      float s[U];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        float part = 0.f;
#pragma unroll
        for (int r = 0; r < DPL; ++r)
          part += qreg[r] * kval[u][r];
        s[u] = warp_reduce_sum(part) * inv_sqrt_d;
      }

      // 3. One softmax update for the group.
      float m_new = m, alpha = 1.f, p[U];
      if constexpr (STUB) {
#pragma unroll
        for (int u = 0; u < U; ++u)
          p[u] = s[u];
      } else {
#pragma unroll
        for (int u = 0; u < U; ++u)
          m_new = fmaxf(m_new, s[u]);
        alpha = expf(m - m_new);
#pragma unroll
        for (int u = 0; u < U; ++u)
          p[u] = expf(s[u] - m_new);
      }

      l *= alpha;
#pragma unroll
      for (int u = 0; u < U; ++u)
        l += p[u];

#pragma unroll
      for (int r = 0; r < DPL; ++r) {
        float t = acc[r] * alpha;
#pragma unroll
        for (int u = 0; u < U; ++u)
          t += p[u] * vval[u][r];
        acc[r] = t;
      }
      m = m_new;
    }

    // 4. Fewer than U keys left: the one key loop.
    for (; j < hi; ++j) {
      const __nv_bfloat16* kj = kx + (size_t)j * d;
      const __nv_bfloat16* vj = vx + (size_t)j * d;

      float part = 0.f;
#pragma unroll
      for (int r = 0; r < DPL; ++r)
        part += qreg[r] * __bfloat162float(kj[lane + r * 32]);
      float s = warp_reduce_sum(part) * inv_sqrt_d;

      float m_new = m, alpha = 1.f, p = s;
      if constexpr (!STUB) {
        m_new = fmaxf(m, s);
        alpha = expf(m - m_new);
        p     = expf(s - m_new);
      }
      l = l * alpha + p;

#pragma unroll
      for (int r = 0; r < DPL; ++r)
        acc[r] = acc[r] * alpha + p * __bfloat162float(vj[lane + r * 32]);
      m = m_new;
    }

    const int slot = bh * num_splits + split;

    if (lane == 0) { m_out[slot] = m; l_out[slot] = l; }
    float* acc_slot = acc_out + (size_t)slot * d;

#pragma unroll
    for (int r = 0; r < DPL; ++r)
      acc_slot[lane + r * 32] = acc[r];
}

__global__ void decode_combine_kernel(
    const float* __restrict__ m_in,
    const float* __restrict__ l_in,
    const float* __restrict__ acc_in,
    __nv_bfloat16* __restrict__ out,
    int H, int d, int num_splits) {
    
    const int bh   = blockIdx.x;
    const int base = bh * num_splits;

    float M = -INFINITY;
    for (int i = 0; i < num_splits; ++i)
        M = fmaxf(M, m_in[base + i]);

    float L = 0.f;
      for (int i = 0; i < num_splits; ++i)
        L += l_in[base + i] * expf(m_in[base + i] - M);

    for (int t = threadIdx.x; t < d; t += blockDim.x) {
      float O = 0.f;
      for (int i = 0; i <num_splits; ++i)
        O += acc_in[(size_t)(base + i) * d + t] * expf(m_in[base + i] - M);
      out[(size_t)bh * d + t] = __float2bfloat16(O / L);
    }
}

inline int decode_num_splits(int bh, int Skv) {
  if (const char* e = std::getenv("DECODE_NUM_SPLITS")) {
    int v = std::atoi(e);
    if (v > 0) return v;
  }
  // 128, not 16: on an A100 the 4096 key shape runs 399 us at 16 splits and 325 us at 128
  // (results/kv4_splits.csv). The cap below still limits short caches.
  int n = 128;
  int cap = Skv / 32; if (cap < 1) cap = 1;
  return n > cap ? cap : n;
}

// Keys per loop pass in the partials kernel. DECODE_UNROLL unset runs
// decode_partials_unrolled_kernel with 8 keys per pass, the fastest at d = 128 on an
// A100 (results/kv4_decode_unroll*.csv). 1, 2 and 4 select other counts. 0 runs the
// original decode_partials_kernel, whose run time loop bound cost up to 3x.
inline int decode_unroll() {
  const char* e = std::getenv("DECODE_UNROLL");
  if (!e) return 8;
  const int u = std::atoi(e);
  TORCH_CHECK(u == 0 || u == 1 || u == 2 || u == 4 || u == 8, "DECODE_UNROLL must be 0, 1, 2, 4 or 8");
  return u;
}

// stub = true launches build B: the same kernel and settings with the softmax removed.
inline void launch_decode_attention(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& out,
    int B, int H, int Skv, int d, bool stub = false) {
  const int bh = B * H;
  const int num_splits = decode_num_splits(bh, Skv);

  auto fopts = q.options().dtype(at::kFloat);
  auto m_scratch    = at::empty({B, H, num_splits},    fopts);
  auto l_scratch    = at::empty({B, H, num_splits},    fopts);
  auto acc_scratch  = at::empty({B, H, num_splits, d}, fopts);

  const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  float* mp = m_scratch.data_ptr<float>();
  float* lp = l_scratch.data_ptr<float>();
  float* ap = acc_scratch.data_ptr<float>();
  
  // Phase A 
  dim3 gridA(bh, num_splits);
  dim3 blockA(32);
#define FA_LAUNCH_UNROLLED(U)                                                                          \
  do {                                                                                                 \
    TORCH_CHECK(d == 64 || d == 128, "DECODE_UNROLL needs d of 64 or 128");                            \
    if (d == 64 && stub)                                                                               \
      decode_partials_unrolled_kernel<U, 2, true><<<gridA, blockA>>>(qp, kp, vp, mp, lp, ap, H, Skv, d, num_splits); \
    else if (d == 64)                                                                                  \
      decode_partials_unrolled_kernel<U, 2, false><<<gridA, blockA>>>(qp, kp, vp, mp, lp, ap, H, Skv, d, num_splits); \
    else if (stub)                                                                                     \
      decode_partials_unrolled_kernel<U, 4, true><<<gridA, blockA>>>(qp, kp, vp, mp, lp, ap, H, Skv, d, num_splits); \
    else                                                                                               \
      decode_partials_unrolled_kernel<U, 4, false><<<gridA, blockA>>>(qp, kp, vp, mp, lp, ap, H, Skv, d, num_splits); \
  } while (0)

  switch (decode_unroll()) {
    case 1:  FA_LAUNCH_UNROLLED(1); break;
    case 2:  FA_LAUNCH_UNROLLED(2); break;
    case 4:  FA_LAUNCH_UNROLLED(4); break;
    case 8:  FA_LAUNCH_UNROLLED(8); break;
    default:
      TORCH_CHECK(!stub, "build B has no DECODE_UNROLL=0 variant");
      decode_partials_kernel<<<gridA, blockA>>>(qp, kp, vp, mp, lp, ap, H, Skv, d, num_splits);
  }
#undef FA_LAUNCH_UNROLLED

  // Phase B 
  dim3 gridB(bh);
  dim3 blockB(128);
  decode_combine_kernel<<<gridB, blockB>>>(mp, lp, ap, op, H, d, num_splits);

}
