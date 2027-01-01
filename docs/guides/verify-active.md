# How do I know BoltCCL is being used?

A silent fallback to another transport (Gloo, NCCL, vllm-metal's MLX ring) would invalidate a benchmark or a debugging session. Use this page when the backend does not seem to be active (no `Platform plugin boltccl is activated` line, or a different `backend=`), and to show that your pipeline runs on BoltCCL.

## 1. The plugin is active

Start vLLM with `VLLM_BOLTCCL_ENABLE=1`. The log of every vLLM process contains:

```text
INFO ... [__init__.py:54] - boltccl -> vllm_boltccl.platform:boltccl_platform_plugin
INFO ... [__init__.py:272] Platform plugin boltccl is activated
```

The first line means vLLM found the plugin; the second means it is enabled. If you see the first but not the second, `VLLM_BOLTCCL_ENABLE=1` is not set in that process. vLLM also prints harmless `Unknown vLLM environment variable detected: VLLM_BOLTCCL_...` warnings for vllm-boltccl's own variables.

On a Mac with vllm-metal, `Platform plugin metal is activated` is correct for the Metal pairing (`VLLM_BOLTCCL_BACKEND=metal`): vllm-metal owns the platform and vllm-boltccl attaches through its transport hooks.

## 2. vLLM initialised its distributed state with the boltccl backend

The worker log shows the backend vLLM chose:

```text
(Worker pid=...) INFO ... [parallel_state.py:...] world_size=2 rank=0 local_rank=0 distributed_init_method=tcp://192.168.77.2:... backend=boltccl
```

`backend=boltccl` is the evidence that vLLM's device group is the `boltccl` backend. Any other value (`gloo`, `nccl`) means the plugin did not take over.

## 3. The installation

```sh
python -m vllm_boltccl.info
```

shows `"process_group": "native"` (the bundled backend, the default), `"backend": "boltccl"` and the BoltCCL versions. `"registered"` is `false` in a plain process and becomes true inside a vLLM process once the plugin activated. If it says `"torch-boltccl"`, `VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl` selected the optional compatibility mode that uses a separately installed torch-boltccl.

## 4. Operation counters and traces

- Inside a worker process, `vllm_boltccl._backend.op_stats()` returns `{operation: {"count", "bytes"}}` submitted to libboltccl by the bundled backend (an internal helper, useful from a debugger or a test); it is empty in the torch-boltccl compatibility mode.
- `VLLM_BOLTCCL_TRACE=1` with `VLLM_BOLTCCL_TRACE_FILE=<path>` records diagnostics in memory and dumps them from a background thread. For the Metal pairing it records each transfer; add `VLLM_BOLTCCL_CHECKSUM=1` to compare byte sums of the sender and receiver. Per-operation timelines of the generic send/recv path need the optional torch-boltccl compatibility mode.

## For benchmarking

Record `python -m vllm_boltccl.info` from every node and the two log lines above next to your results. Compare against `backend=boltccl`, not against an assumption.
