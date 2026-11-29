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
// Write C and D like decode_partials_unrolled_kernel: d / 32 as a template parameter
// (a run time bound kept the baseline's values out of registers), U keys per pass.

// Build C (stub = false) and build D (stub = true: softmax removed).
inline void launch_decode_attention_kv4(
    const at::Tensor& q, const at::Tensor& k_rec, const at::Tensor& v_rec,
    const at::Tensor& scale_table, at::Tensor& out,
    int B, int H, int Skv, int d, bool stub) {
  TORCH_CHECK(false, "kv4 decode kernel is not implemented (csrc/decode_kv4.cuh)");
}

// Build B: the BF16 decode kernel with the softmax removed. It is
// decode_partials_unrolled_kernel<U, DPL, STUB = true> in decode.cuh, launched with
// the same split count and DECODE_UNROLL as build A, so A minus B is the softmax alone.
inline void launch_decode_attention_stub(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& out,
    int B, int H, int Skv, int d) {
  launch_decode_attention(q, k, v, out, B, H, Skv, d, /*stub=*/true);
}
