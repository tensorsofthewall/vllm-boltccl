// vllm-boltccl's private c10d backend ("boltccl"): the minimal ProcessGroup vLLM's GroupCoordinator needs, written directly against libboltccl's C ABI.
// Supported: all_reduce (SUM), broadcast, all_gather, 2-rank gather, barrier, send/recv. Every other collective throws NotImplementedError.
// This is deliberately not torch-boltccl: it shares no code, no package and no registration with it.
#pragma once

#include "completion_worker.hpp"
#include "tensor_adapter.hpp"

#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>

#include <map>
#include <mutex>

namespace vllm_boltccl
{

// Per-process count and bytes of every operation submitted to libboltccl (a cheap proof that traffic took this backend); not a timeline.
std::map<std::string, std::pair<uint64_t, uint64_t>> op_stats();
void reset_op_stats();

// Live groups of this process, by a number that is never reused: lets the Python side destroy every communicator in a chosen order and time, exactly once each
// (vllm_boltccl.lifecycle), without holding a Python reference to a group that torch.distributed owns.
struct LiveGroup
{
    std::uint64_t id;
    int rank;
    int world_size;
};
struct ShutdownResult
{
    bool found = false, ok = false;
    double ms = 0;
    std::string error;
};
class ProcessGroupBOLTCCL;
void register_group(const c10::intrusive_ptr<ProcessGroupBOLTCCL> &group);
void unregister_group(std::uint64_t id);
std::vector<LiveGroup> live_groups();
ShutdownResult shutdown_group(std::uint64_t id);

class ProcessGroupBOLTCCL : public c10d::Backend
{
public:
    ProcessGroupBOLTCCL(const c10::intrusive_ptr<c10d::Store> &store, int rank, int world_size, std::chrono::milliseconds timeout);
    ~ProcessGroupBOLTCCL() override;
    // The registry (live_groups) holds weak references, and a weak reference delays the destructor (and so the release of the members, the store among them) past the end of the
    // last strong reference. So when the last owner lets go the communicator is destroyed and the registry entry dropped here, exactly as before the registry existed.
    void release_resources() override;

    const std::string getBackendName() const override { return "boltccl"; }
    void setTimeout(std::chrono::milliseconds timeout) override { timeout_ = timeout; }
    void shutdown() override;
    // True while the communicator exists (not yet shut down or aborted away); a one-rank group never has one.
    bool live() const;
    void set_registry_id(std::uint64_t id) { registry_id_ = id; }
    std::uint64_t registry_id() const { return registry_id_; }
    // Communicator-wide and destructive: outstanding Works fail and later operations throw.
    void abort() override;

    c10::intrusive_ptr<c10d::Work> allreduce(std::vector<at::Tensor> &tensors, const c10d::AllreduceOptions &opts = c10d::AllreduceOptions()) override;
    c10::intrusive_ptr<c10d::Work> broadcast(std::vector<at::Tensor> &tensors, const c10d::BroadcastOptions &opts = c10d::BroadcastOptions()) override;
    c10::intrusive_ptr<c10d::Work> allgather(
        std::vector<std::vector<at::Tensor>> &outputTensors, std::vector<at::Tensor> &inputTensors,
        const c10d::AllgatherOptions &opts = c10d::AllgatherOptions()) override;
    c10::intrusive_ptr<c10d::Work> gather(
        std::vector<std::vector<at::Tensor>> &outputTensors, std::vector<at::Tensor> &inputTensors,
        const c10d::GatherOptions &opts = c10d::GatherOptions()) override;
    c10::intrusive_ptr<c10d::Work> barrier(const c10d::BarrierOptions &opts = c10d::BarrierOptions()) override;
    c10::intrusive_ptr<c10d::Work> send(std::vector<at::Tensor> &tensors, int dstRank, int tag) override;
    c10::intrusive_ptr<c10d::Work> recv(std::vector<at::Tensor> &tensors, int srcRank, int tag) override;

private:
    void reap();
    void require_peers(const char *op) const;
    // A collective this rank refuses on its own arguments (a tensor that cannot be mapped, a root out of range) never reaches libboltccl, so the peers would
    // pair their copy of it with this rank's next operation. Aborting the group makes the refusal terminal on every rank, as libboltccl does for a rejected
    // collective. Refusals every rank makes alike (an operation the backend does not implement, a one-rank group) are not rank-local and do not abort.
    // Never throws; the caller rethrows the original error.
    void reject_collective(const char *op, const char *why) noexcept;
    std::shared_ptr<WorkState> new_state(const char *name, std::vector<at::Tensor> tensors) const;
    c10::intrusive_ptr<c10d::Work> trivially_done(std::shared_ptr<WorkState> state, c10d::OpType op);
    c10::intrusive_ptr<c10d::Work> submit(std::shared_ptr<WorkState> state, c10d::OpType op);
    c10::intrusive_ptr<c10d::Work> p2p(std::vector<at::Tensor> &tensors, int peer, bool is_send);

    c10::intrusive_ptr<c10d::Store> store_;
    std::chrono::milliseconds timeout_;
    // Guards comm_/completion_ and serializes submission; never held while waiting for an operation.
    mutable std::mutex mutex_;
    boltcclComm_t comm_ = nullptr;
    bool shut_down_ = false;
    std::uint64_t registry_id_ = 0;
    std::unique_ptr<CompletionWorker> completion_;
};

} // namespace vllm_boltccl
