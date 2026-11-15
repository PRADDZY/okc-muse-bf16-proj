"""S016: iterate only the certified local route suffix for Marlin SiLU."""
import argparse
from pathlib import Path

from serving.build_candidates import replace_once
from serving.foundation_candidates import export_foundation, parent_source

MUSE = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"
PYTHON = "python/sglang/kernels/ops/activation/marlin_indexed_silu.py"
CUDA = "python/sglang/kernels/jit/csrc/elementwise/marlin_indexed_activation.cuh"

PYTHON_SOURCE = '''"""SiLU on original Marlin route slots, indexed by certified local tables."""
import torch

from sglang.kernels.jit.utils import (
    cache_once, get_activation_cuda_cflags, is_arch_support_pdl, load_jit, make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op


@cache_once
def _module(dtype):
    args = make_cpp_args(dtype, is_arch_support_pdl())
    return load_jit(
        "marlin_indexed_activation", *args,
        cuda_files=["elementwise/marlin_indexed_activation.cuh"],
        extra_cuda_cflags=get_activation_cuda_cflags(),
        cuda_wrappers=[("run", f"MarlinIndexedActivationKernel<{args}>::run")],
    )


@register_custom_op(mutates_args=["out"])
def marlin_indexed_silu_and_mul(
    input: torch.Tensor,
    out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    block_size: int,
) -> None:
    """Consume [padded_tokens, inactive_blocks]; preserve original route addresses.

    Tables must come from the same local-ID aligner as both Marlin GEMMs.
    Every live route must occur exactly once in the certified active suffix.
    """
    _module(input.dtype).run(input, out, sorted_token_ids, num_tokens_post_padded, block_size)
'''

CUDA_SOURCE = '''#include "activation.cuh"
#include <algorithm>

namespace sglang {

struct MarlinIndexedActivationParams {
  const void* input;
  void* output;
  const int32_t* sorted_ids;
  const int32_t* counts;
  uint32_t num_routes;
  uint32_t hidden_dim;
  uint32_t block_size;
};

template <typename T, bool kUsePDL>
__global__ void marlin_indexed_silu_kernel(const __grid_constant__ MarlinIndexedActivationParams p) {
  using namespace device;
  constexpr uint32_t kVecSize = kMaxVecBytes / sizeof(T);
  using vec_t = AlignedVector<T, kVecSize>;
  const uint32_t num_vecs = p.hidden_dim / kVecSize;
  const uint32_t tiles_per_route = div_ceil(num_vecs, uint32_t{256});
  // Wait before every upstream read, including metadata. Trigger only after the
  // entire persistent loop; a dependent GEMM must never observe a partial loop.
  PDLWaitPrimary<kUsePDL>();
  const int2 counts = __ldg(reinterpret_cast<const int2*>(p.counts));
  const uint32_t first = static_cast<uint32_t>(counts.y) * p.block_size;
  const uint32_t rows = static_cast<uint32_t>(counts.x) - first;
  const uint64_t tasks = static_cast<uint64_t>(rows) * tiles_per_route;
  for (uint64_t task = blockIdx.x; task < tasks; task += gridDim.x) {
    const uint32_t route = static_cast<uint32_t>(p.sorted_ids[first + task / tiles_per_route]);
    const uint32_t offset = (task % tiles_per_route) * blockDim.x + threadIdx.x;
    if (route < p.num_routes && offset < num_vecs) {
      const uint64_t input_offset = static_cast<uint64_t>(route) * (2 * num_vecs) + offset;
      const auto gate = device::load_as<vec_t>(p.input, input_offset);
      const auto up = device::load_as<vec_t>(p.input, input_offset + num_vecs);
      vec_t output;
#pragma unroll
      for (int i = 0; i < kVecSize; ++i) {
        const float gate_f32 = device::cast<fp32_t>(gate[i]);
        const float up_f32 = device::cast<fp32_t>(up[i]);
        output[i] = device::cast<T>(apply_activation_f32<ActivationKind::kSiLU>(gate_f32) * up_f32);
      }
      device::store_as<vec_t>(p.output, output, static_cast<uint64_t>(route) * num_vecs + offset);
    }
  }
  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
}

template <typename T, bool kUsePDL>
struct MarlinIndexedActivationKernel {
  static void run(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView sorted_ids,
      tvm::ffi::TensorView counts,
      int64_t block_size) {
    using namespace host;
    auto N = SymbolicSize{"routes"};
    auto D = SymbolicSize{"hidden"};
    auto I = SymbolicSize{"gate_up"};
    auto S = SymbolicSize{"sorted_capacity"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({N, I}).with_dtype<T>().with_device(device_).verify(input);
    TensorMatcher({N, D}).with_dtype<T>().with_device(device_).verify(output);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device_).verify(counts);
    RuntimeCheck(I.unwrap() == 2 * D.unwrap(), "invalid gate/up width");
    RuntimeCheck(D.unwrap() > 0 && D.unwrap() % (device::kMaxVecBytes / sizeof(T)) == 0,
                 "hidden width must be divisible by the activation vector size");
    RuntimeCheck(N.unwrap() <= std::numeric_limits<uint32_t>::max(), "too many routes");
    RuntimeCheck(block_size == 8 || block_size == 16 || block_size == 32 ||
                 block_size == 48 || block_size == 64, "invalid Marlin block size");
    RuntimeCheck(reinterpret_cast<uintptr_t>(counts.data_ptr()) % 8 == 0, "unaligned count pair");
    if (N.unwrap() == 0) return;
    int sms = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_.unwrap().device_id));
    constexpr uint32_t kThreads = 256;
    const uint64_t vecs = static_cast<uint64_t>(N.unwrap()) *
                          (D.unwrap() / (device::kMaxVecBytes / sizeof(T)));
    // Eight CTAs/SM is the ordinary 256-thread occupancy ceiling. This bounds
    // scheduling independently of remote route count without host metadata reads.
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(
        div_ceil(vecs, uint64_t{kThreads}), static_cast<uint64_t>(sms) * 8));
    const auto params = MarlinIndexedActivationParams{
        .input = input.data_ptr(), .output = output.data_ptr(),
        .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
        .counts = static_cast<const int32_t*>(counts.data_ptr()),
        .num_routes = static_cast<uint32_t>(N.unwrap()),
        .hidden_dim = static_cast<uint32_t>(D.unwrap()),
        .block_size = static_cast<uint32_t>(block_size),
    };
    LaunchKernel(dim3(blocks), dim3(kThreads), device_.unwrap()).enable_pdl(kUsePDL)(
        marlin_indexed_silu_kernel<T, kUsePDL>, params);
  }
};

}  // namespace sglang
'''


def updates():
    source = parent_source(MUSE)
    source = replace_once(source,
        "        from sglang.kernels.ops.activation.activation import silu_and_mul\n",
        "        from sglang.kernels.ops.activation.marlin_indexed_silu import marlin_indexed_silu_and_mul\n")
    source = replace_once(source,
        """        silu_and_mul(
            cache1.view(-1, gemm1_n),
            cache2,
            expert_ids=local_topk_ids.view(-1),
            expert_step=1,
        )
""",
        """        marlin_indexed_silu_and_mul(
            cache1.view(-1, gemm1_n),
            cache2,
            sorted_token_ids,
            num_tokens_post_padded,
            block_size_m,
        )
""")
    return {MUSE: source, PYTHON: PYTHON_SOURCE, CUDA: CUDA_SOURCE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.source is not None:
        from serving import build_candidates
        build_candidates.SOURCE = args.source
    export_foundation("S016-indexed-silu", "indexed_silu", updates())


if __name__ == "__main__":
    main()
