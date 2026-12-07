#pragma once
// Decode over FP8 keys with 4 bit values (k8v4). Record: fused_attention/k8v4.py.
// Key side guide: notes/kv-memory/k8v4-kernel/tasks/guide-k8v4-key-side.md.
//
// Compiled only when FA_K8V4_IMPLEMENTED is defined (setup.py: FA_K8V4=1). Without it
// this file is empty, so builds A to D compile exactly as before.
//
// Jae wrote four gaps, each marked with a JAE GAP n comment:
//   1. the key load, step 1 of k8v4_keys
//   2. the key decode by table lookup, k8_decode<0>
//   3. the key decode by bit construction, k8_decode<1>
//   4. the score scaling after the warp sum, step 2 of k8v4_keys
#ifdef FA_K8V4_IMPLEMENTED

#include <torch/extension.h>
#include <cuda_bf16.h>
#include "common.cuh"
#include "decode.cuh"
#include "decode_kv4.cuh"

// Everything outside the four gaps copies decode_kv4.cuh: one warp per (batch head,
// split), the same lane mapping (lane i owns elements [NIB * i, NIB * i + NIB),
// NIB = D / 32), decode_num_splits(), DECODE_UNROLL, the same softmax, the same value
// path and decode_combine_kernel unchanged.
//
// Keys: one E4M3 byte per element, element e at byte e, key stride D bytes.
// Values: the kv4 record, stride D / 2 + D / 16, decoded by kv4_decode<1> (the corrected
// bit placement, the kv4 default) and scaled by stab, exactly as in build C.
//
// stab is the kv4 scale table in shared memory: half the E4M3 value of every byte
// 0..255, sign included (kv4.kernel_scale_table).

// Key decoder, a template parameter of the kernel. DECODE_K8_UNPACK selects it:
// 0 (default) table lookup, 1 bit construction.
//   w: the lane's key word, its element e in byte e (bits 8e .. 8e + 7).
// Where the factor of 2 of decoder 0 goes is part of gaps 2 and 4.
template <int UNPACK>
__device__ __forceinline__ float k8_decode(uint32_t w, int e, const float* stab) {
  if constexpr (UNPACK == 0) {
    // ---- JAE GAP 2: key decode, table lookup (DECODE_K8_UNPACK=0) ----
    return stab[(w >> (8 * e)) & 0xFF];
  } else {
    // ---- JAE GAP 3: key decode, bit construction (DECODE_K8_UNPACK=1) ----
    const uint32_t b    = (w >> (8 * e)) & 0xFF;  // this element's byte
    const uint32_t sign = (b & 0x80u) << 24;      // bit 7 -> bit 31
    const uint32_t mag  = b & 0x7Fu;              // exponent and mantissa, 7 bits
    if (mag < 8u) {                               // exponent field 0: zero, subnormals 
      const float sub = (float)mag * 0x1p-9f;
      return sign ? -sub : sub;
    }
    return __uint_as_float(sign | ((mag << 20) + 0x3C000000u));
  }
}

inline int decode_k8_unpack() {
  const char* e = std::getenv("DECODE_K8_UNPACK");
  if (!e) return 0;
  const int v = std::atoi(e);
  TORCH_CHECK(v == 0 || v == 1, "DECODE_K8_UNPACK must be 0 or 1");
  return v;
}

// Read and attend over N consecutive keys starting at key j. Every load comes first,
// then N scores, then one softmax update, as in kv4_keys.
template <int N, int D, bool STUB, int UNPACK>
__device__ __forceinline__ void k8v4_keys(
    const uint8_t* __restrict__ kx, const uint8_t* __restrict__ vx, int j, int lane,
    const float* stab, const float (&qreg)[D / 32], float inv_sqrt_d,
    float& m, float& l, float (&acc)[D / 32]) {
  constexpr int NIB = D / 32;               // elements per lane: 4 at d = 128, 2 at d = 64
  constexpr int RK  = D;                    // key bytes per key
  constexpr int RV  = D / 2 + D / 16;       // value record bytes: 72 or 36
  const int sidx    = lane * NIB / 16;      // this lane's value block of 16, so its scale byte

  // 1. Loads. kw[u] holds this lane's NIB key bytes of key j + u, element e in byte e.
  //    Values exactly as in kv4_keys.
  uint32_t kw[N], vc[N], vs[N];
#pragma unroll
  for (int u = 0; u < N; ++u) {
    const uint8_t* kr = kx + (size_t)(j + u) * RK;
    const uint8_t* vr = vx + (size_t)(j + u) * RV;
    // ---- JAE GAP 1: key load, one word per lane ----
    if constexpr (D == 128) {
      kw[u] = reinterpret_cast<const uint32_t*>(kr)[lane];
    } else {
      kw[u] = reinterpret_cast<const uint16_t*>(kr)[lane];
    }
    if constexpr (D == 128) {
      vc[u] = reinterpret_cast<const uint16_t*>(vr)[lane];
    } else {
      vc[u] = vr[lane];
    }
    vs[u] = vr[D / 2 + sidx];
  }

  // 2. Scores. No block scale on keys: the lane sum goes straight into the warp sum.
  float s[N];
#pragma unroll
  for (int u = 0; u < N; ++u) {
    float part = 0.f;
#pragma unroll
    for (int e = 0; e < NIB; ++e)
      part += qreg[e] * k8_decode<UNPACK>(kw[u], e, stab);
    const float sum = warp_reduce_sum(part);
    // ---- JAE GAP 4: score scaling, s[u] from sum (inv_sqrt_d, and any decoder 0 factor) ----
    if constexpr (UNPACK == 0) {
      s[u] = sum * (2.f * inv_sqrt_d);
    } else {
      s[u] = sum * inv_sqrt_d;
    }
  }

  // 3. Softmax for the group (build E), or the score as the weight (build G).
  float m_new = m, alpha = 1.f, p[N];
  if constexpr (STUB) {
#pragma unroll
    for (int u = 0; u < N; ++u)
      p[u] = s[u];
  } else {
#pragma unroll
    for (int u = 0; u < N; ++u)
      m_new = fmaxf(m_new, s[u]);
    alpha = expf(m - m_new);
#pragma unroll
    for (int u = 0; u < N; ++u)
      p[u] = expf(s[u] - m_new);
  }

  l *= alpha;
#pragma unroll
  for (int u = 0; u < N; ++u)
    l += p[u];

  // 4. Values, as in kv4_keys: the weight and the block scale multiply once per key.
  float w[N];
#pragma unroll
  for (int u = 0; u < N; ++u)
    w[u] = p[u] * stab[vs[u]];
#pragma unroll
  for (int e = 0; e < NIB; ++e) {
    float t = acc[e] * alpha;
#pragma unroll
    for (int u = 0; u < N; ++u)
      t += w[u] * kv4_decode<1>(vc[u], e);
    acc[e] = t;
  }
  m = m_new;
}

// One warp per (batch head, split), as decode_partials_kv4_kernel. Build G keeps m at 0,
// as builds B and D do.
template <int U, int D, bool STUB, int UNPACK>
__global__ void decode_partials_k8v4_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k,
    const uint8_t* __restrict__ v,
    const float* __restrict__ scale_table,
    float* __restrict__ m_out,
    float* __restrict__ l_out,
    float* __restrict__ acc_out,
    int Skv, int num_splits) {
  constexpr int NIB = D / 32;
  constexpr int RK  = D;
  constexpr int RV  = D / 2 + D / 16;

  // 256 entries in shared memory: value scales, and keys under decoder 0.
  __shared__ float stab[256];
  for (int i = threadIdx.x; i < 256; i += 32)
    stab[i] = scale_table[i];
  __syncwarp();

  const int bh    = blockIdx.x;
  const int split = blockIdx.y;
  const int lane  = threadIdx.x;

  const int chunk = (Skv + num_splits - 1) / num_splits;
  const int lo    = split * chunk;
  const int hi    = min(lo + chunk, Skv);

  const float inv_sqrt_d = rsqrtf((float)D);
  float qreg[NIB], acc[NIB];
#pragma unroll
  for (int e = 0; e < NIB; ++e) {
    qreg[e] = __bfloat162float(q[(size_t)bh * D + lane * NIB + e]);
    acc[e]  = 0.f;
  }
  float m = STUB ? 0.f : -INFINITY, l = 0.f;

  const uint8_t* kx = k + (size_t)bh * Skv * RK;
  const uint8_t* vx = v + (size_t)bh * Skv * RV;

  int j = lo;
  for (; j + U <= hi; j += U)
    k8v4_keys<U, D, STUB, UNPACK>(kx, vx, j, lane, stab, qreg, inv_sqrt_d, m, l, acc);
  for (; j < hi; ++j)
    k8v4_keys<1, D, STUB, UNPACK>(kx, vx, j, lane, stab, qreg, inv_sqrt_d, m, l, acc);

  const int slot = bh * num_splits + split;
  if (lane == 0) { m_out[slot] = m; l_out[slot] = l; }
#pragma unroll
  for (int e = 0; e < NIB; ++e)
    acc_out[(size_t)slot * D + lane * NIB + e] = acc[e];
}

// Build E (stub = false) and build G (stub = true: softmax removed). Same split count
// and DECODE_UNROLL as builds A and C; DECODE_UNROLL=0 runs one key per pass, as in C.
inline void launch_decode_attention_k8v4(
    const at::Tensor& q, const at::Tensor& k_fp8, const at::Tensor& v_rec,
    const at::Tensor& scale_table, at::Tensor& out,
    int B, int H, int Skv, int d, bool stub) {
  const int bh = B * H;
  const int num_splits = decode_num_splits(bh, Skv);
  int unroll = decode_unroll();
  if (unroll == 0) unroll = 1;
  const int unpack = decode_k8_unpack();

  auto fopts = q.options().dtype(at::kFloat);
  auto m_scratch   = at::empty({B, H, num_splits},    fopts);
  auto l_scratch   = at::empty({B, H, num_splits},    fopts);
  auto acc_scratch = at::empty({B, H, num_splits, d}, fopts);

  const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  const uint8_t* kp = k_fp8.data_ptr<uint8_t>();
  const uint8_t* vp = v_rec.data_ptr<uint8_t>();
  const float* tp = scale_table.data_ptr<float>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  float* mp = m_scratch.data_ptr<float>();
  float* lp = l_scratch.data_ptr<float>();
  float* ap = acc_scratch.data_ptr<float>();

  dim3 gridA(bh, num_splits);
  dim3 blockA(32);
#define FA_K8(U, D, S, K) \
  decode_partials_k8v4_kernel<U, D, S, K><<<gridA, blockA>>>(qp, kp, vp, tp, mp, lp, ap, Skv, num_splits)
#define FA_K8_S(U, D, S)                                   \
  do {                                                     \
    if (unpack == 1) FA_K8(U, D, S, 1); else FA_K8(U, D, S, 0); \
  } while (0)
#define FA_K8_D(U, D)                                      \
  do {                                                     \
    if (stub) FA_K8_S(U, D, true); else FA_K8_S(U, D, false); \
  } while (0)
#define FA_K8_U(U)                                         \
  do {                                                     \
    if (d == 128) FA_K8_D(U, 128); else FA_K8_D(U, 64);    \
  } while (0)
  switch (unroll) {
    case 2:  FA_K8_U(2); break;
    case 4:  FA_K8_U(4); break;
    case 8:  FA_K8_U(8); break;
    default: FA_K8_U(1);
  }
#undef FA_K8_U
#undef FA_K8_D
#undef FA_K8_S
#undef FA_K8

  dim3 gridB(bh);
  dim3 blockB(128);
  decode_combine_kernel<<<gridB, blockB>>>(mp, lp, ap, op, H, d, num_splits);
}

#endif  // FA_K8V4_IMPLEMENTED
