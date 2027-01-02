# Framework compatibility

vllm-boltccl works with the vLLM and PyTorch you already have wherever that is technically possible, and it does not upgrade or downgrade either. This page separates what was **run**, what was **read**, what is **best effort** and what is **known not to work**, and lists the vLLM interfaces behind those statements.

## What each word means

| Status | Meaning | Today |
|---|---|---|
| Validated | run end to end (CUDA and CPU pipeline over the Thunderbolt link) | vLLM **0.31.0** with PyTorch 2.13.0 |
| Source-audited | the sources were compared against the interfaces below: API compatibility from reading, **not** runtime validation; not run with vllm-boltccl yet | vLLM **0.36.0** (its CUDA wheel pins PyTorch 2.14.0) |
| Declared best-effort range | `>=0.31.0,<0.37.0`, the packaging and start-up-note range between the validated and the newest audited version. It is a declaration, not evidence: versions 0.32 to 0.35 were not run, and similar interfaces at the two endpoints do not establish them. A separate source audit of the CUDA-and-Metal path only is in the next section | 0.32 to 0.35 (untested) |
| Best effort | any other version: used if every required interface is present, with one informative note that says nothing was established for it | everything outside the lists above, inside or outside the range |
| Known incompatible | refused with an error that names the reason | no vLLM *version* is known to be incompatible; one *pairing* is currently incompatible with this integration, see below |

An untested version is not treated as incompatible. A missing required interface is always an error that names the interface and the vLLM version found; it never falls through silently. The checks live in one module, `vllm_boltccl/_vllm_compat.py`, and `compatibility.json` records the same lists (`tools/check_compatibility_manifest.py` keeps them in step).

## Pairings on vLLM 0.36.0

| Pairing | 0.31.0 | 0.36.0 |
|---|---|---|
| CUDA and CUDA (pipeline, TCP) | not run | source-audited, run pending |
| CUDA and CPU | validated (with `VLLM_USE_V2_MODEL_RUNNER=0` on both hosts) | source-audited, run pending: the CPU runner changed, see the table |
| CUDA and Metal (vllm-metal) | validated (vLLM 0.31.0, PyTorch 2.13, vllm-metal fork tag `v0.31.0-tbccl1`; the wheels are the `+torch2.13` ones, shipped inside a ZIP archive per platform) | **currently incompatible with this integration**: refused at start-up |

CUDA and Metal on vLLM 0.36.0 is currently incompatible with this integration (this is integration work that has not been done, not a limit of heterogeneous pipelines). vLLM 0.36.0 has only the V2 model runner (the V1 runner and `VLLM_USE_V2_MODEL_RUNNER` are gone). Every pipeline rank of the V2 runner creates a second device group (`make_sibling_device_group`, a collective over all ranks) and takes part in a per-step sampled-token broadcast. vllm-metal does neither: it relays sampled tokens through the scheduler and switches asynchronous scheduling off for pipelines. The Metal row-order protocol also hooks the V1 runner. The start-up refusal protects users from a pipeline that would hang or mis-order rows. The validated route stays vLLM 0.31.0, PyTorch 2.13 and the vllm-metal fork tag `v0.31.0-tbccl1`. Nothing is claimed about cross-version pipelines (for example vLLM 0.36.0 on Linux with another vllm-metal on the Mac).

## CUDA and Metal by vLLM version

Source-audited findings for this one pairing (read from the sources, **not run**; the audit says nothing about CUDA-CPU or CUDA-CUDA, and a plugin that imports, or a communicator API that matches, is **not** evidence that a pipeline works):

| vLLM | Status for CUDA and Metal | Basis |
|---|---|---|
| **0.31.0** | **validated**: the previously hardware-validated pairing (vllm-metal fork tag `v0.31.0-tbccl1`, `VLLM_USE_V2_MODEL_RUNNER=0`); the installation route is unchanged | run on the physical link |
| 0.32.0, 0.33.0 | **unvalidated compatibility candidates, not supported configurations** | the V1 model runner, its selection flag, `sync_and_gather_intermediate_tensors` and the relevant tensor-dict communication paths are retained |
| **0.34.0 and later** | **incompatible with the existing CUDA-Metal integration**, not only 0.36.0 | vLLM 0.34.0 removes Model Runner V1 (upstream PR #63373); the row-order hook points no longer exist |
| 0.35, 0.36 | incompatible, as above; the V2 runner adds `PPTransport` and `PPBroadcast` abstractions (0.35 and 0.36) and 0.36 an intermediate-tensor specification exchange | as above, plus the V2 pipeline protocol described under follow-up work |

vllm-metal: **0.32.0 moved** `vllm_metal.pytorch_backend.tensor_bridge` to `vllm_metal.tensor_bridge`; the bridge implementation is **byte-identical through vllm-metal 0.36.0**. The transport already looks in both places (`vllm_boltccl/backends/metal.py`), so the relocation alone is not an obstacle for the 0.32 and 0.33 candidates.

The row-order hook is **not installed unconditionally.** the workers' `execute_model` (`_HeteroLayouts` in `worker.py`, shared by the CUDA and CPU workers) installs the row-order and group hooks only when the pipeline peer is a Metal stage (`_pipeline_peer_kind() == "metal"`), and before that checks the runner for the hook points and raises an error that names the missing one. A CUDA-CUDA or CUDA-CPU pipeline never touches them, so newer vLLM versions are neither claimed nor refused for those pairings on this evidence.

## vllm-metal for 0.36.0: kept local, no tag

A synchronized vllm-metal source (branch `sync/v0.36.0.post1` in a local worktree, based on upstream `v0.36.0.post1`) and the version-specific patch `vllm_boltccl/patches/vllm-metal-0001-pluggable-pp-transport-v0.36.0.post1.patch` are kept as development material. **No fork tag is created for them, intentionally**, and nothing is published: the patch applies cleanly but a Metal stage cannot currently be used with vLLM 0.36.0 (above), so a tag would advertise a configuration that does not work. The `v0.31.0-tbccl1` tag is unchanged.

## Follow-up work: CUDA-Metal on the newer model runner

**Post-release priority:** one proper Model Runner V2 integration, targeting vLLM 0.36.0 or the then-current stable version. It is not started in this release, no fork tag is created for it and no hardware validation is added before the release. Row-order validation is **not weakened** to make any version compatible. Its acceptance run exercises single-request and concurrent inference, mixed prefill and decode, both CUDA-Metal stage orientations and graceful shutdown. The work items:

- Actual batch row ordering and intermediate-tensor preparation on the V2 runner (the equivalent of the V1 hook points).
- Matching the pipeline broadcast and the sibling process-group operations on the Metal stage.
- The `PPTransport` and `PPBroadcast` abstractions introduced in 0.35 and 0.36.
- The intermediate-tensor specification exchange added in 0.36.
- An updated version-specific vllm-metal transport patch (the 0.36.0.post1 one in `vllm_boltccl/patches/` is the starting point).

What an integration has to solve, as found by reading vLLM 0.36.0 and vllm-metal `v0.36.0.post1`:

- The V1 model runner is gone, so the row-order hook points (`sync_and_gather_intermediate_tensors`, `input_batch.req_ids`/`num_reqs`) do not exist; the row-order protocol needs equivalents on the V2 runner.
- The V2 runner builds a `PPHandler` that creates a sibling device group (`make_sibling_device_group("pp_broadcast")`, a world-collective `new_group`) and broadcasts sampled tokens (int64 tokens, int32 counts) from the last pipeline rank every step. The vllm-metal worker takes part in neither; either it implements both, or the integration has to keep the handler off the heterogeneous path.
- `VLLM_PP_TRANSPORT` defaults to `auto`, which tries CUDA copy engines on CUDA. On a heterogeneous pair that would start a collective the Metal rank never enters, so the plugin forces `nccl` and refuses `copy_engine` (done); upstream vllm-metal has no pluggable pipeline transport to attach to.

## The interface table

"Use" says what vllm-boltccl does with the symbol; "Action" what was done about the difference. 0.31.0 and 0.36.0 were compared from their source distributions.

| Symbol | 0.31.0 | 0.36.0 | Use | Action |
|---|---|---|---|---|
| `vllm.platforms` plugin resolution (`vllm.platform_plugins` entry point) | detection calls the plugin, logs a failure at debug level and falls back; the chosen plugin is called a second time to get the class name | same, but the failure is logged at warning level | platform plugin | a setup failure is kept and raised when the platform class is resolved (vLLM does not catch that), so a failure cannot silently fall back to the NCCL platform |
| `Platform.dist_backend`, `check_and_update_config`, `get_device_communicator_cls` | present | unchanged | `BoltcclCudaPlatform` / `BoltcclCpuPlatform` override them | none; presence is checked |
| `CudaPlatform`, `CpuPlatform` | present | present (`CpuPlatform` adds `uses_standalone_cpu_model_runner`) | subclassed | none |
| `GroupCoordinator` device-communicator construction | `cls(cpu_group=, device=, device_group=, unique_name=, use_all2all=)` | identical | our `__init__` takes `**kwargs` | none |
| `DeviceCommunicatorBase.__init__` | `(cpu_group, device, device_group, unique_name, global_ranks, global_world_size, use_all2all)` | identical | subclassed | none; parameter names are checked |
| `all_reduce`, `all_gather`, `send`, `recv`, `broadcast`, `gather`, `reduce_scatter`, `all_gatherv`, `reduce_scatterv` | present | present | overridden or refused (2-rank groups only) | none |
| `destroy`, `dispatch_router_logits`, `dispatch`, `combine`, `batch_isend_irecv` | present | **still present** (also on the new retired-communicator class) | inherited | none: these are not removed |
| `update_mask`, `allocate_combine_input`, `combine_into_output`, `supports_sharded_sequential_sampling`, `retire_device_collectives`, `reduce_scatterv_into_output`, `get_symmetric_memory_buffer`, `all_to_all_single` | absent | **added** with defaults | inherited | one subclass serves both method sets; the defaults are correct for a group without an expert-parallel manager |
| `supports_tensor_dict` (read with `getattr`) and `GroupCoordinator.use_cpu_custom_send_recv` | CPU platform only | same | the CPU tensor-dict fast path | none |
| `GroupCoordinator.send_tensor_dict` / `recv_tensor_dict` / `isend_tensor_dict` / `irecv_tensor_dict` | present; on the CPU platform they dispatch to `device_communicator.send_tensor_dict(dict, dst)` / `recv_tensor_dict(src)`, the CUDA platform uses the generic path on `device_group` | same dispatch | CPU fast path and the Metal row-order wrappers | none; presence is checked |
| `TensorMetadata`, `_split_tensor_dict` (private), `send_object`, `recv_object` | present | **identical** (AST comparison) | wire format of the CPU fast path | none; pinned by `tests/test_wire_vllm_parity.py` |
| pipeline transport of activations | the worker calls the group's `isend`/`irecv_tensor_dict` | the worker goes through `vllm.distributed.pp_transport`; `VLLM_PP_TRANSPORT=auto` (default) tries CUDA **copy engines** on CUDA, which bypass the device group and, with a CPU peer, start a collective the CPU rank never enters | device-group transport | on a vLLM that has `pp_transport`, `VLLM_PP_TRANSPORT` is set to `nccl` (vLLM's name for "the group's own send and receive", here BoltCCL) unless you set it; `copy_engine` is refused |
| V2 runner pipeline protocol | V1 runner is the validated one (`VLLM_USE_V2_MODEL_RUNNER=0`) | V2 runner only; per-step sampled-token broadcast over a second ("sibling") device group | uses `broadcast` and `new_group` on the `boltccl` backend | CUDA and CUDA, and CUDA and CPU: the primitives are supported by the backend and the protocol is read, not run. CUDA and Metal: not supported (above) |
| `Worker.get_supported_kv_cache_layouts` (`WorkerBase`), `execute_model`, `shutdown`, `load_model` | present | present | worker subclasses | none; presence is checked |
| `CPUWorker` | extends `Worker`, V1 CPU runner | extends `Worker`, standalone CPU runner with its own `PPHandler` | `BoltcclCpuWorker` | the receive buffer is created only by a runner that leaves it to the warm-up (no `pp_handler`) |
| model-runner hook points (`sync_and_gather_intermediate_tensors`, `input_batch.req_ids`/`num_reqs`) | V1 runner | **removed** with the V1 runner | Metal row-order protocol only | installed only when the pipeline peer is a Metal stage; then checked, and a missing hook point is an error naming it. A CUDA or CPU pair never touches them |
| CPU attention KV-cache layout (`LBHNC`) | `LBHNC` | `LBHNC` | heterogeneous layout agreement | none |
| `vllm.v1.utils.kill_process_tree`, `WorkerProc.shutdown`, `MultiprocExecutor.shutdown` | present | present | opt-in shutdown hooks (patched on import, a failed patch is recorded and never fatal) | none |
| `vllm.utils.network_utils.get_ip` | present | present | the Metal worker (vllm-metal) | none |

## PyTorch

The compiled extension links PyTorch's C++ interface, which is stable only inside one minor series. Each binary is therefore built for one series and refuses a different one **before** it is loaded (`vllm_boltccl/_build_info.py` records the build's torch; `VLLM_BOLTCCL_ALLOW_TORCH_MISMATCH=1` overrides the check at your own risk). The PyTorch stable ABI does not cover this extension (c10d `ProcessGroup` backends and tensor internals are not part of it), and this release does not attempt a backend rewrite for it.

| Series | Status |
|---|---|
| 2.14 | the PyPI wheel; vLLM 0.36.0 needs PyTorch 2.14.0 exactly. Built from the same source as the others; not yet built or run |
| 2.13 | validated (2.13.0) with vLLM 0.31.0; served as a GitHub-release wheel with the local version `+torch2.13` (inside a neutrally named ZIP archive per platform; unzip, then `pip install --no-deps`), or by a source build |
| 2.16 and others | source build against the installed PyTorch: untested |

See [installation](../getting-started/install.md) for the commands, including a build against the PyTorch you have without replacing it.

## Reference environments

Exact versions to reproduce the two configurations: [reference environments](reference-environments.md).
