#include <torch/extension.h>

// Defined in attention.cu 
at::Tensor fused_attention(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v);
at::Tensor fused_attention_kv4(const at::Tensor& q, const at::Tensor& k_rec, const at::Tensor& v_rec,
                               const at::Tensor& scale_table, bool stub);
at::Tensor fused_attention_decode_stub(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v);
#ifdef FA_K8V4_IMPLEMENTED
at::Tensor fused_attention_k8v4(const at::Tensor& q, const at::Tensor& k_fp8, const at::Tensor& v_rec,
                                const at::Tensor& scale_table, bool stub);
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_attention", &fused_attention, "Fused online-softmax attention (CUDA)");
  m.def("fused_attention_kv4", &fused_attention_kv4, "Decode attention over a 4 bit KV cache (CUDA)");
  m.def("fused_attention_decode_stub", &fused_attention_decode_stub, "BF16 decode with the softmax removed (CUDA)");
#ifdef FA_K8V4_IMPLEMENTED
  m.def("fused_attention_k8v4", &fused_attention_k8v4, "Decode attention over FP8 keys and 4 bit values (CUDA)");
#endif
}

