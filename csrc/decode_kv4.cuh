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
// Builds C and D follow decode_partials_unrolled_kernel in decode.cuh: d is a template
// parameter so every loop bound is known when compiling (a run time bound kept the
// baseline's arrays out of registers), and U keys are loaded before any is used.

// Twice the magnitude of an E2M1 code, with its sign. The eight magnitudes
// {0, 0.5, 1, 1.5, 2, 3, 4, 6} doubled are {0, 1, 2, 3, 4, 6, 8, 12}, one hex digit each
// of 0xC8643210; scale_table holds half of each E4M3 scale to undo the doubling.
__device__ __forceinline__ float e2m1_times_2(uint32_t code) {
  const float mag = (float)((0xC8643210u >> (4 * (code & 7))) & 0xF);
  return (code & 8) ? -mag : mag;
}

// The same value with no table and no int to float conversion: the code's sign goes to
// bit 31 of a float and its three magnitude bits to bits 22..24 (two exponent bits and
// the top mantissa bit). That float is e2m1 * 2^-126 (a subnormal when the exponent
// bits are 0), so one multiply by 2^127 gives twice the magnitude, exactly. The idea is
// the BF16 placement in sgl-project/sglang#53503, moved to FP32.
//
// This is the form its author, xwzheng1020, corrected there. Shifting the nibble down
// first keeps every shift count non-negative for any e (the first version shifted left
// by 22 - 4 * e, which is negative, and undefined, for e of 6 or 7). The multiply is
// inline PTX with no .ftz, so --use_fast_math cannot flush the subnormal 0.5 code to 0.
__device__ __forceinline__ float e2m1_times_2_bits(uint32_t w, int e) {
  const uint32_t n = w >> (4 * e);                      // nibble e in bits 0..3
  const uint32_t bits = ((n << 28) & 0x80000000u)       // sign
                      | ((n << 22) & 0x01C00000u);      // eem
  float r;
  asm("mul.rn.f32 %0, %1, 0f7F000000;" : "=f"(r) : "f"(__uint_as_float(bits)));  // * 2^127
  return r;
}

// The first version, kept only to time against the corrected one. Correct for e in
// 0..3, which is all this kernel uses, and only without fast math.
__device__ __forceinline__ float e2m1_times_2_bits_v1(uint32_t w, int e) {
  const uint32_t bits = ((w << (28 - 4 * e)) & 0x80000000u) | ((w << (22 - 4 * e)) & 0x01C00000u);
  return __uint_as_float(bits) * 0x1p127f;
}

// Decoder choice, a template parameter of the kernel. DECODE_KV4_UNPACK selects it:
// 1 (default) the corrected bit placement, 0 the 0xC8643210 table, 2 the first bit placement.
template <int UNPACK>
__device__ __forceinline__ float kv4_decode(uint32_t w, int e) {
  if constexpr (UNPACK == 1) return e2m1_times_2_bits(w, e);
  else if constexpr (UNPACK == 2) return e2m1_times_2_bits_v1(w, e);
  else return e2m1_times_2((w >> (4 * e)) & 0xF);
}

inline int decode_kv4_unpack() {
  const char* e = std::getenv("DECODE_KV4_UNPACK");
  if (!e) return 1;
  const int v = std::atoi(e);
  TORCH_CHECK(v == 0 || v == 1 || v == 2, "DECODE_KV4_UNPACK must be 0, 1 or 2");
  return v;
}

// Read and attend over N consecutive keys starting at key j. Every load comes first,
// then N scores, then one softmax update, as in decode_partials_unrolled_kernel.
template <int N, int D, bool STUB, int UNPACK>
__device__ __forceinline__ void kv4_keys(
    const uint8_t* __restrict__ kx, const uint8_t* __restrict__ vx, int j, int lane,
    const float* stab, const float (&qreg)[D / 32], float inv_sqrt_d,
    float& m, float& l, float (&acc)[D / 32]) {
  constexpr int NIB = D / 32;               // elements per lane: 4 at d = 128, 2 at d = 64
  constexpr int R   = D / 2 + D / 16;       // record bytes: 72 or 36
  const int sidx    = lane * NIB / 16;      // this lane's block of 16, so its scale byte

  // 1. Loads. At d = 128 a lane's 4 codes are one uint16; at d = 64 its 2 codes are one byte.
  uint32_t kc[N], vc[N];
  uint32_t ks[N], vs[N];
#pragma unroll
  for (int u = 0; u < N; ++u) {
    const uint8_t* kr = kx + (size_t)(j + u) * R;
    const uint8_t* vr = vx + (size_t)(j + u) * R;
    if constexpr (D == 128) {
      kc[u] = reinterpret_cast<const uint16_t*>(kr)[lane];
      vc[u] = reinterpret_cast<const uint16_t*>(vr)[lane];
    } else {
      kc[u] = kr[lane];
      vc[u] = vr[lane];
    }
    ks[u] = kr[D / 2 + sidx];
    vs[u] = vr[D / 2 + sidx];
  }

  // 2. Scores. Each lane applies its own block's scale before the warp sum, because
  //    lanes in different blocks have different scales.
  float s[N];
#pragma unroll
  for (int u = 0; u < N; ++u) {
    float part = 0.f;
#pragma unroll
    for (int e = 0; e < NIB; ++e)
      part += qreg[e] * kv4_decode<UNPACK>(kc[u], e);
    s[u] = warp_reduce_sum(part * stab[ks[u]]) * inv_sqrt_d;
  }

  // 3. Softmax for the group (build C), or the score as the weight (build D).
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

  // 4. Values: the weight and the block scale multiply once per key, then each element.
  float w[N];
#pragma unroll
  for (int u = 0; u < N; ++u)
    w[u] = p[u] * stab[vs[u]];
#pragma unroll
  for (int e = 0; e < NIB; ++e) {
    float t = acc[e] * alpha;
#pragma unroll
    for (int u = 0; u < N; ++u)
      t += w[u] * kv4_decode<UNPACK>(vc[u], e);
    acc[e] = t;
  }
  m = m_new;
}

// One warp per (batch head, split), like decode_partials_kernel. Lane i owns elements
// [NIB * i, NIB * i + NIB), so it writes its partial sums there; decode_combine_kernel
// indexes acc by element and is reused unchanged. Build D keeps m at 0, as build B does.
template <int U, int D, bool STUB, int UNPACK>
__global__ void decode_partials_kv4_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k,
    const uint8_t* __restrict__ v,
    const float* __restrict__ scale_table,
    float* __restrict__ m_out,
    float* __restrict__ l_out,
    float* __restrict__ acc_out,
    int Skv, int num_splits) {
  constexpr int NIB = D / 32;
  constexpr int R   = D / 2 + D / 16;

  // 256 scales in shared memory: every key needs two lookups, by a byte from the record.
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

  const uint8_t* kx = k + (size_t)bh * Skv * R;
  const uint8_t* vx = v + (size_t)bh * Skv * R;

  int j = lo;
  for (; j + U <= hi; j += U)
    kv4_keys<U, D, STUB, UNPACK>(kx, vx, j, lane, stab, qreg, inv_sqrt_d, m, l, acc);
  for (; j < hi; ++j)
    kv4_keys<1, D, STUB, UNPACK>(kx, vx, j, lane, stab, qreg, inv_sqrt_d, m, l, acc);

  const int slot = bh * num_splits + split;
  if (lane == 0) { m_out[slot] = m; l_out[slot] = l; }
#pragma unroll
  for (int e = 0; e < NIB; ++e)
    acc_out[(size_t)slot * D + lane * NIB + e] = acc[e];
}

// Build C (stub = false) and build D (stub = true: softmax removed). Same split count
// and DECODE_UNROLL as the baseline; DECODE_UNROLL=0, the original BF16 kernel, has no
// 4 bit twin, so it runs one key per pass here.
inline void launch_decode_attention_kv4(
    const at::Tensor& q, const at::Tensor& k_rec, const at::Tensor& v_rec,
    const at::Tensor& scale_table, at::Tensor& out,
    int B, int H, int Skv, int d, bool stub) {
  const int bh = B * H;
  const int num_splits = decode_num_splits(bh, Skv);
  int unroll = decode_unroll();
  if (unroll == 0) unroll = 1;
  const int unpack = decode_kv4_unpack();

  auto fopts = q.options().dtype(at::kFloat);
  auto m_scratch   = at::empty({B, H, num_splits},    fopts);
  auto l_scratch   = at::empty({B, H, num_splits},    fopts);
  auto acc_scratch = at::empty({B, H, num_splits, d}, fopts);

  const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  const uint8_t* kp = k_rec.data_ptr<uint8_t>();
  const uint8_t* vp = v_rec.data_ptr<uint8_t>();
  const float* tp = scale_table.data_ptr<float>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  float* mp = m_scratch.data_ptr<float>();
  float* lp = l_scratch.data_ptr<float>();
  float* ap = acc_scratch.data_ptr<float>();

  dim3 gridA(bh, num_splits);
  dim3 blockA(32);
#define FA_KV4(U, D, S, B) \
  decode_partials_kv4_kernel<U, D, S, B><<<gridA, blockA>>>(qp, kp, vp, tp, mp, lp, ap, Skv, num_splits)
#define FA_KV4_S(U, D, S)                                  \
  do {                                                     \
    if (unpack == 1) FA_KV4(U, D, S, 1);                   \
    else if (unpack == 2) FA_KV4(U, D, S, 2);              \
    else FA_KV4(U, D, S, 0);                               \
  } while (0)
#define FA_KV4_D(U, D)                                     \
  do {                                                     \
    if (stub) FA_KV4_S(U, D, true); else FA_KV4_S(U, D, false); \
  } while (0)
#define FA_KV4_U(U)                                        \
  do {                                                     \
    if (d == 128) FA_KV4_D(U, 128); else FA_KV4_D(U, 64);  \
  } while (0)
  switch (unroll) {
    case 2:  FA_KV4_U(2); break;
    case 4:  FA_KV4_U(4); break;
    case 8:  FA_KV4_U(8); break;
    default: FA_KV4_U(1);
  }
#undef FA_KV4_U
#undef FA_KV4_D
#undef FA_KV4_S
#undef FA_KV4

  dim3 gridB(bh);
  dim3 blockB(128);
  decode_combine_kernel<<<gridB, blockB>>>(mp, lp, ap, op, H, d, num_splits);
}

// Build B: the BF16 decode kernel with the softmax removed. It is
// decode_partials_unrolled_kernel<U, DPL, STUB = true> in decode.cuh, launched with
// the same split count and DECODE_UNROLL as build A, so A minus B is the softmax alone.
inline void launch_decode_attention_stub(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& out,
    int B, int H, int Skv, int d) {
  launch_decode_attention(q, k, v, out, B, H, Skv, d, /*stub=*/true);
}
