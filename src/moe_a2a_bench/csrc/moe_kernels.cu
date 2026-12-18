// CUDA kernels for the token permutation around an expert-parallel all-to-all.
//
// gather_rows: out[i, :] = x[idx[i], :]
//   Pure data movement, so it is dtype-agnostic: rows are copied as raw bytes with
//   16-byte vector loads when the row size allows it.
//
// combine: out[t, :] = sum_k gate[t, k] * back[inv[t * top_k + k], :]
//   Each token gathers its own top_k results instead of every result scatter-adding
//   into its token (index_add). No atomics, a single pass over the data, fp32
//   accumulation, and bit-for-bit deterministic output.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int kThreads = 256;

template <typename VecT>
__global__ void gather_rows_kernel(const VecT* __restrict__ x, const int64_t* __restrict__ idx,
                                   VecT* __restrict__ out, int64_t vecs_per_row) {
  const int64_t row = blockIdx.x;
  const VecT* src = x + idx[row] * vecs_per_row;
  VecT* dst = out + row * vecs_per_row;
  for (int64_t v = threadIdx.x; v < vecs_per_row; v += blockDim.x) dst[v] = src[v];
}

template <typename scalar_t>
__global__ void combine_kernel(const scalar_t* __restrict__ back, const int64_t* __restrict__ inv,
                               const float* __restrict__ gate, scalar_t* __restrict__ out,
                               int64_t top_k, int64_t hidden) {
  const int64_t token = blockIdx.x;
  const int64_t* pos = inv + token * top_k;
  const float* g = gate + token * top_k;
  for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
    float acc = 0.f;
    for (int64_t k = 0; k < top_k; ++k) acc += g[k] * static_cast<float>(back[pos[k] * hidden + h]);
    out[token * hidden + h] = static_cast<scalar_t>(acc);
  }
}

void check_index(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt64 && t.is_contiguous(),
              name, " must be a contiguous int64 CUDA tensor");
}

}  // namespace

torch::Tensor gather_rows(const torch::Tensor& x, const torch::Tensor& idx, torch::Tensor out) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous(), "x must be a contiguous 2-D CUDA tensor");
  check_index(idx, "idx");
  TORCH_CHECK(out.is_contiguous() && out.dim() == 2 && out.size(1) == x.size(1) &&
                  out.size(0) >= idx.numel() && out.scalar_type() == x.scalar_type(),
              "out must be contiguous with at least idx.numel() rows of x's width and dtype");
  const int64_t rows = idx.numel();
  if (rows == 0) return out;
  const c10::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int64_t row_bytes = x.size(1) * x.element_size();
  const bool aligned = reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                       reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0;
  if (row_bytes % 16 == 0 && aligned) {
    gather_rows_kernel<int4><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const int4*>(x.data_ptr()), idx.data_ptr<int64_t>(), static_cast<int4*>(out.data_ptr()),
        row_bytes / 16);
  } else {
    gather_rows_kernel<uint8_t><<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
        static_cast<const uint8_t*>(x.data_ptr()), idx.data_ptr<int64_t>(),
        static_cast<uint8_t*>(out.data_ptr()), row_bytes);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor combine(const torch::Tensor& back, const torch::Tensor& inv, const torch::Tensor& gate,
                      int64_t top_k) {
  TORCH_CHECK(back.is_cuda() && back.dim() == 2 && back.is_contiguous(),
              "back must be a contiguous 2-D CUDA tensor");
  check_index(inv, "inv");
  TORCH_CHECK(gate.is_cuda() && gate.scalar_type() == torch::kFloat32 && gate.is_contiguous() &&
                  gate.numel() == inv.numel(),
              "gate must be a contiguous float32 CUDA tensor with one weight per (token, expert) pair");
  TORCH_CHECK(top_k > 0 && inv.numel() % top_k == 0, "inv.numel() must be a multiple of top_k");
  const int64_t tokens = inv.numel() / top_k;
  const int64_t hidden = back.size(1);
  auto out = torch::empty({tokens, hidden}, back.options());
  if (tokens == 0) return out;
  const c10::cuda::CUDAGuard guard(back.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, back.scalar_type(),
                                  "moe_combine", [&] {
                                    combine_kernel<scalar_t><<<static_cast<unsigned int>(tokens), kThreads, 0, stream>>>(
                                        back.data_ptr<scalar_t>(), inv.data_ptr<int64_t>(),
                                        gate.data_ptr<float>(), out.data_ptr<scalar_t>(), top_k, hidden);
                                  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gather_rows", &gather_rows, "out[i] = x[idx[i]] (vectorized row gather)");
  m.def("combine", &combine, "Atomic-free, deterministic gate-weighted combine");
}
