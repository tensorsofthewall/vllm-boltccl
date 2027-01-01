// Shared helpers for vllm-boltccl's private c10d backend: result-code mapping and the Work state shared between the user-visible Work and the completion thread.
// Everything here talks to libboltccl through its stable C ABI (boltccl/boltccl.h) only.
#pragma once

#include <ATen/ATen.h>
#include <ATen/core/ivalue.h>
#include <ATen/core/ivalue_inl.h>
#include <c10/util/Exception.h>
#include <torch/csrc/distributed/c10d/Work.hpp>

#include <boltccl/boltccl.h>

#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace vllm_boltccl
{

inline std::string work_error_text(boltcclWork_t work, boltcclResult_t rc)
{
    std::string text = boltcclGetResultString(rc);
    size_t required = 0;
    if (work && boltcclWorkGetErrorString(work, nullptr, 0, &required) == BOLTCCL_SUCCESS && required > 1)
    {
        std::string buf(required, '\0');
        if (boltcclWorkGetErrorString(work, buf.data(), buf.size(), &required) == BOLTCCL_SUCCESS) text = buf.c_str();
    }
    return text;
}

[[noreturn]] inline void throw_result(const std::string &what, boltcclResult_t rc, const std::string &detail)
{
    switch (rc)
    {
    case BOLTCCL_INVALID_ARGUMENT: TORCH_CHECK_VALUE(false, "vllm-boltccl: invalid argument: ", what, ": ", detail);
    case BOLTCCL_UNSUPPORTED: TORCH_CHECK_NOT_IMPLEMENTED(false, "vllm-boltccl: unsupported operation: ", what, ": ", detail);
    default: break;
    }
    const char *category = "communicator failure";
    switch (rc)
    {
    case BOLTCCL_TRANSPORT_ERROR: category = "transport error"; break;
    case BOLTCCL_TIMEOUT: category = "timeout"; break;
    case BOLTCCL_DEVICE_ERROR: category = "device error"; break;
    case BOLTCCL_ABORTED: category = "aborted"; break;
    case BOLTCCL_RESOURCE_EXHAUSTED: category = "resource exhausted"; break;
    case BOLTCCL_PROTOCOL_MISMATCH: category = "protocol mismatch"; break;
    case BOLTCCL_INTERNAL_ERROR: category = "internal error"; break;
    default: break;
    }
    TORCH_CHECK(false, "vllm-boltccl: ", category, ": ", what, ": ", detail);
}

inline void check_call(const char *what, boltcclResult_t rc)
{
    if (rc != BOLTCCL_SUCCESS) throw_result(what, rc, boltcclGetResultString(rc));
}

// Owns one or more libboltccl Work handles plus every tensor the operation reads or writes: a boltcclBuffer is non-owning, so the tensors must outlive the
// operation even when the caller drops its Work early.
struct WorkState
{
    std::vector<at::Tensor> tensors; // what Work::result() and the Future yield
    std::vector<at::Tensor> retained;
    std::vector<boltcclWork_t> works;  // empty = trivially complete (zero bytes)
    c10::intrusive_ptr<c10::ivalue::Future> future;
    std::string op_name;

    WorkState() = default;
    WorkState(const WorkState &) = delete;
    WorkState &operator=(const WorkState &) = delete;
    ~WorkState()
    {
        for (auto w : works) boltcclWorkDestroy(w);
    }

    bool is_completed() const
    {
        for (auto w : works)
        {
            int32_t done = 0;
            boltcclResult_t op = BOLTCCL_SUCCESS;
            if (boltcclWorkTest(w, &done, &op) == BOLTCCL_SUCCESS && !done) return false;
        }
        return true;
    }
    // Waits for every handle; returns the first failure (and its text) or BOLTCCL_SUCCESS.
    boltcclResult_t wait(std::string *error)
    {
        boltcclResult_t first = BOLTCCL_SUCCESS;
        for (auto w : works)
        {
            boltcclResult_t op = BOLTCCL_SUCCESS;
            boltcclResult_t rc = boltcclWorkWait(w, &op);
            if (rc != BOLTCCL_SUCCESS) op = rc;
            if (op != BOLTCCL_SUCCESS && first == BOLTCCL_SUCCESS)
            {
                first = op;
                if (error) *error = work_error_text(w, op);
            }
        }
        return first;
    }
    boltcclResult_t status(std::string *error) const
    {
        for (auto w : works)
        {
            int32_t done = 0;
            boltcclResult_t op = BOLTCCL_SUCCESS;
            if (boltcclWorkTest(w, &done, &op) == BOLTCCL_SUCCESS && done && op != BOLTCCL_SUCCESS)
            {
                if (error) *error = work_error_text(w, op);
                return op;
            }
        }
        return BOLTCCL_SUCCESS;
    }
};

class WorkBOLTCCL : public c10d::Work
{
public:
    WorkBOLTCCL(int rank, c10d::OpType op, std::shared_ptr<WorkState> state)
        : c10d::Work(rank, op, nullptr, state->tensors), state_(std::move(state))
    {
    }
    bool isCompleted() override { return state_->is_completed(); }
    bool isSuccess() const override { return state_->status(nullptr) == BOLTCCL_SUCCESS; }
    std::exception_ptr exception() const override
    {
        std::string err;
        const auto rc = state_->status(&err);
        if (rc == BOLTCCL_SUCCESS) return nullptr;
        return std::make_exception_ptr(std::runtime_error("vllm-boltccl: " + state_->op_name + " failed: " + err));
    }
    // timeout == 0 (c10d kNoTimeout): block until done. Otherwise a bounded wait that does not cancel the BoltCCL operation.
    bool wait(std::chrono::milliseconds timeout = kNoTimeout) override
    {
        if (timeout.count() == 0)
        {
            std::string err;
            const auto rc = state_->wait(&err);
            if (rc != BOLTCCL_SUCCESS) throw_result(state_->op_name, rc, err);
            return true;
        }
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        for (auto w : state_->works)
        {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            int32_t done = 0;
            boltcclResult_t op = BOLTCCL_SUCCESS;
            check_call("wait", boltcclWorkWaitFor(w, left.count() > 0 ? static_cast<uint64_t>(left.count()) : 0, &done, &op));
            TORCH_CHECK(
                done, "vllm-boltccl: timeout: ", state_->op_name, " did not complete within ", timeout.count(),
                " ms (the underlying BoltCCL operation is not cancelled and may still complete)");
            if (op != BOLTCCL_SUCCESS) throw_result(state_->op_name, op, work_error_text(w, op));
        }
        return true;
    }
    void synchronize() override { wait(); }
    c10::intrusive_ptr<c10::ivalue::Future> getFuture() override { return state_->future; }
    std::vector<at::Tensor> result() override { return state_->tensors; }

private:
    std::shared_ptr<WorkState> state_;
};

} // namespace vllm_boltccl
