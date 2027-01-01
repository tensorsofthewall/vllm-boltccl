// The single narrow conversion between PyTorch tensors and libboltccl's C ABI buffer description. Never copies and never calls .contiguous():
// the boltcclBuffer aliases the tensor's own storage. CPU and CUDA tensors only (vllm-metal hands the transport CPU aliases of its MLX arrays).
#pragma once

#include "common.hpp"

#include <torch/csrc/distributed/c10d/Types.hpp>

namespace vllm_boltccl
{

struct BoltcclBuffer
{
    boltcclBuffer buffer;
    boltcclExecContext context;
    uint64_t count = 0;
    boltcclDataType_t datatype = BOLTCCL_FLOAT32;
};

// bytes_only: send/recv/broadcast/all_gather move any dense contiguous dtype as raw bytes; reductions need a BoltCCL numeric dtype.
BoltcclBuffer to_boltccl_buffer(const at::Tensor &t, bool bytes_only = false);
boltcclDataType_t to_boltccl_dtype(at::ScalarType type);
void require_sum(const c10d::ReduceOp &op);

} // namespace vllm_boltccl
