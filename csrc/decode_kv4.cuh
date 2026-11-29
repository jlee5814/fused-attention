#pragma once
#include <torch/extension.h>
#include <cuda_bf16.h>
#include "common.cuh"
#include "decode.cuh"

// Decode over a 4 bit KV cache. Design: docs/kv4-decode.md. Record: fused_attention/kv4.py.
//
// One vector of d elements is d/2 bytes of E2M1 codes (two per byte, even element
// in the low nibble) followed by d/16 E4M3 scale bytes, one per block of 16.
//
// Intended lane mapping (differs from decode.cuh, which strides by 32):
//   d = 128: lane i owns elements [4i, 4i+4), read as one uint16 at byte 2i.
//   d =  64: lane i owns elements [2i, 2i+2), read as one uint8  at byte  i.
//   A block of 16 elements is 4 adjacent lanes at d = 128 (scale byte i / 4) and
//   8 adjacent lanes at d = 64 (scale byte i / 8).
//   q must be loaded in the same order.
//
// scale_table is float[256]: half the E4M3 value of each byte, so a code decodes as
//   mag2 = (0xC8643210u >> (4 * (code & 7))) & 0xF;   value = sign * mag2 * scale_table[byte]
//
// Use decode_num_splits() from decode.cuh for the split count, so DECODE_NUM_SPLITS
// and bench/sweep_kv4.py --splits drive this kernel as they drive the baseline.
//
// The 4 bit kernel (builds C and D) is not written; its launcher fails loudly so the
// tests and benchmarks report "not implemented" instead of wrong numbers. Build B is below.

// Build C (stub = false) and build D (stub = true: softmax removed).
inline void launch_decode_attention_kv4(
    const at::Tensor& q, const at::Tensor& k_rec, const at::Tensor& v_rec,
    const at::Tensor& scale_table, at::Tensor& out,
    int B, int H, int Skv, int d, bool stub) {
  TORCH_CHECK(false, "kv4 decode kernel is not implemented (csrc/decode_kv4.cuh)");
}

// Build B: decode_partials_kernel from decode.cuh with the softmax removed, to time
// the loads apart from the exponentials. Per key it still loads K, forms the score s
// and loads V. The weight of a key is s itself and nothing is rescaled, so the two
// expf and the fmaxf are gone. s must reach acc: if it did not, the compiler would
// drop the K loads and this build would stream half the bytes.
// m stays 0, so decode_combine_kernel scales every split by expf(0) = 1 and is reused.
// The output is sum_j(s_j * v_j) / sum_j(s_j). It is not attention.
__global__ void decode_partials_stub_kernel(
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

    const __nv_bfloat16* kx = k + (size_t)bh * Skv * d;
    const __nv_bfloat16* vx = v + (size_t)bh * Skv * d;

    float l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int j = lo; j < hi; ++j) {
      const __nv_bfloat16* kj = kx + (size_t)j * d;
      const __nv_bfloat16* vj = vx + (size_t)j * d;

      float part = 0.f;

#pragma unroll
      for (int r = 0; r < dpl; ++r)
        part += qreg[r] * __bfloat162float(kj[lane + r * 32]);
      const float s = warp_reduce_sum(part) * rsqrtf((float)d);

      // Stub: where the baseline has m_new, alpha = expf(..), p = expf(..).
      const float p = s;
      l += p;

#pragma unroll
      for (int r = 0; r < dpl; ++r)
        acc[r] += p * __bfloat162float(vj[lane + r * 32]);
    }

    const int slot = bh * num_splits + split;

    if (lane == 0) { m_out[slot] = 0.f; l_out[slot] = l; }
    float* acc_slot = acc_out + (size_t)slot * d;

#pragma unroll
    for (int r = 0; r < dpl; ++r)
      acc_slot[lane + r * 32] = acc[r];
}

// Same launch as launch_decode_attention: grid (BH, num_splits), one warp per block.
inline void launch_decode_attention_stub(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& out,
    int B, int H, int Skv, int d) {
  const int bh = B * H;
  const int num_splits = decode_num_splits(bh, Skv);

  auto fopts = q.options().dtype(at::kFloat);
  auto m_scratch   = at::empty({B, H, num_splits},    fopts);
  auto l_scratch   = at::empty({B, H, num_splits},    fopts);
  auto acc_scratch = at::empty({B, H, num_splits, d}, fopts);

  const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  float* mp = m_scratch.data_ptr<float>();
  float* lp = l_scratch.data_ptr<float>();
  float* ap = acc_scratch.data_ptr<float>();

  dim3 gridA(bh, num_splits);
  dim3 blockA(32);
  decode_partials_stub_kernel<<<gridA, blockA>>>(qp, kp, vp, mp, lp, ap, H, Skv, d, num_splits);

  dim3 gridB(bh);
  dim3 blockB(128);
  decode_combine_kernel<<<gridB, blockB>>>(mp, lp, ap, op, H, d, num_splits);
}
