#include <torch/extension.h>
#include <cuda_bf16.h>
#include "decode.cuh"
#include "decode_kv4.cuh"
#include "prefill.cuh"

at::Tensor fused_attention(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "inputs must be blfloat16");
  TORCH_CHECK(q.dim() == 4, "expected (B, H, S_q, d)");

  const int B   = q.size(0);
  const int H   = q.size(1);
  const int Sq  = q.size(2);
  const int d   = q.size(3);
  const int Skv = k.size(2);

  auto out = at::empty_like(q);

  if (Sq == 1) {
    launch_decode_attention(q, k, v, out, B, H, Skv, d);
  } else {
    launch_prefill_attention(q, k, v, out, B, H, Sq, Skv, d);
  }
  return out;
}

at::Tensor fused_attention_kv4(const at::Tensor& q, const at::Tensor& k_rec, const at::Tensor& v_rec,
                               const at::Tensor& scale_table, bool stub) {
  TORCH_CHECK(q.is_cuda() && k_rec.is_cuda() && v_rec.is_cuda() && scale_table.is_cuda(),
              "inputs must be CUDA tensors");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bfloat16");
  TORCH_CHECK(k_rec.scalar_type() == at::kByte && v_rec.scalar_type() == at::kByte,
              "k_rec and v_rec must be uint8 records");
  TORCH_CHECK(scale_table.scalar_type() == at::kFloat && scale_table.numel() == 256,
              "scale_table must be float32[256]");
  TORCH_CHECK(q.dim() == 4 && q.size(2) == 1, "expected q of shape (B, H, 1, d)");
  TORCH_CHECK(k_rec.dim() == 4, "expected k_rec of shape (B, H, S_kv, d/2 + d/16)");

  const int B   = q.size(0);
  const int H   = q.size(1);
  const int d   = q.size(3);
  const int Skv = k_rec.size(2);
  TORCH_CHECK(k_rec.size(0) == B && k_rec.size(1) == H, "k_rec batch and heads must match q");
  TORCH_CHECK(d == 64 || d == 128, "kv4 decode supports d = 64 or 128");
  TORCH_CHECK(k_rec.size(3) == d / 2 + d / 16 && v_rec.sizes() == k_rec.sizes(),
              "record width must be d/2 + d/16 bytes");
  TORCH_CHECK(k_rec.is_contiguous() && v_rec.is_contiguous(), "records must be contiguous");

  auto out = at::empty_like(q);
  launch_decode_attention_kv4(q, k_rec, v_rec, scale_table, out, B, H, Skv, d, stub);
  return out;
}

at::Tensor fused_attention_decode_stub(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "inputs must be bfloat16");
  TORCH_CHECK(q.dim() == 4 && q.size(2) == 1, "expected q of shape (B, H, 1, d)");

  auto out = at::empty_like(q);
  launch_decode_attention_stub(q, k, v, out, q.size(0), q.size(1), k.size(2), q.size(3));
  return out;
}

#ifdef FA_K8V4_IMPLEMENTED
#include "decode_k8v4.cuh"

// FP8 keys with 4 bit values (fused_attention/k8v4.py). Same checks as fused_attention_kv4,
// with key width d and value width d/2 + d/16.
at::Tensor fused_attention_k8v4(const at::Tensor& q, const at::Tensor& k_fp8, const at::Tensor& v_rec,
                                const at::Tensor& scale_table, bool stub) {
  TORCH_CHECK(q.is_cuda() && k_fp8.is_cuda() && v_rec.is_cuda() && scale_table.is_cuda(),
              "inputs must be CUDA tensors");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bfloat16");
  TORCH_CHECK(k_fp8.scalar_type() == at::kByte && v_rec.scalar_type() == at::kByte,
              "k_fp8 and v_rec must be uint8 records");
  TORCH_CHECK(scale_table.scalar_type() == at::kFloat && scale_table.numel() == 256,
              "scale_table must be float32[256]");
  TORCH_CHECK(q.dim() == 4 && q.size(2) == 1, "expected q of shape (B, H, 1, d)");
  TORCH_CHECK(k_fp8.dim() == 4, "expected k_fp8 of shape (B, H, S_kv, d)");
  TORCH_CHECK(v_rec.dim() == 4, "expected v_rec of shape (B, H, S_kv, d/2 + d/16)");

  const int B   = q.size(0);
  const int H   = q.size(1);
  const int d   = q.size(3);
  const int Skv = k_fp8.size(2);
  TORCH_CHECK(k_fp8.size(0) == B && k_fp8.size(1) == H, "k_fp8 batch and heads must match q");
  TORCH_CHECK(d == 64 || d == 128, "k8v4 decode supports d = 64 or 128");
  TORCH_CHECK(k_fp8.size(3) == d, "key width must be d bytes");
  TORCH_CHECK(v_rec.size(0) == B && v_rec.size(1) == H && v_rec.size(2) == Skv &&
              v_rec.size(3) == d / 2 + d / 16, "value record width must be d/2 + d/16 bytes");
  TORCH_CHECK(k_fp8.is_contiguous() && v_rec.is_contiguous(), "records must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(k_fp8.data_ptr()) % 4 == 0, "k_fp8 must be 4 byte aligned");

  auto out = at::empty_like(q);
  launch_decode_attention_k8v4(q, k_fp8, v_rec, scale_table, out, B, H, Skv, d, stub);
  return out;
}
#endif  // FA_K8V4_IMPLEMENTED
