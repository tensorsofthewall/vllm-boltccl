"""vLLM platform plugin: the CUDA / CPU platform the host would pick anyway, with exactly two behavioral differences:
the distributed backend is "boltccl" and the device communicator class is BOLTCCLDeviceCommunicator.

Selected through vLLM's public `vllm.platform_plugins` entry point; active only when VLLM_BOLTCCL_ENABLE=1 (so installing the
package changes nothing by default). Nothing from the base platforms (workers, attention backends, kernels) is copied.
VLLM_BOLTCCL_PLATFORM=cpu|cuda forces the base platform (default: cuda when a CUDA device exists, else cpu).
"""
import os
import sys

from . import _vllm_compat as compat

# Which vLLM versions were run (VALIDATED_VLLM), only read (SOURCE_AUDITED_VLLM) or must be refused (KNOWN_INCOMPATIBLE_VLLM) is defined in _vllm_compat.py;
# an untested version is used if every required interface is present and gets one informative note.
VALIDATED_VLLM = compat.VALIDATED_VLLM

# vLLM discards what an out-of-tree platform plugin raises while it probes the plugins (it logs at debug or warning level and falls back to its own CUDA platform,
# which would silently use NCCL). A failure of the plugin's setup is therefore kept here and raised when the platform class is resolved, which vLLM does not catch.
_setup_error = None


def _check_vllm_version() -> None:
    """Informative one-time note on a vLLM that is not validated; raises for a known-incompatible one. Uses package metadata, not ``import vllm``: this runs
    inside vLLM's platform resolution and must not trigger it again."""
    compat.note_version()


def _guarded_setup(fn) -> None:
    global _setup_error
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - deferred on purpose, see _setup_error
        _setup_error = e
        import logging

        logging.getLogger("vllm_boltccl").error("vllm-boltccl: setup failed: %s: %s", type(e).__name__, e)


def _fail_closed_for_metal(error: Exception) -> None:
    """Metal mode: vllm-boltccl declines to be the platform, so the deferred raise in ``_prepare_platform`` never happens, and vllm-metal (which owns the platform)
    would carry on with its own backend and transport (gloo / its own transport), i.e. silently not what was asked for with VLLM_BOLTCCL_ENABLE=1. The hooks were
    already pointed at vllm-boltccl (``backends.set_metal_hooks``); here the failure is made to surface where they are used: creating a "boltccl" c10d group raises
    the setup error (unless another provider already owns that name, whose own refusal is the setup error), and the pipeline transport refuses to be built
    (``BOLTCCLMetalPipelineTransport``, which reads ``_setup_error``)."""
    import torch.distributed as dist

    from ._backend import BACKEND_NAME

    message = f"vllm-boltccl: the setup failed, so no group or transport is created with it ({type(error).__name__}: {error}); unset VLLM_BOLTCCL_ENABLE to run without it"

    def create_backend(store, rank, world_size, timeout):
        raise RuntimeError(message) from error

    try:
        if BACKEND_NAME not in dist.Backend.backend_list:
            dist.Backend.register_backend(BACKEND_NAME, create_backend, devices=["cpu"])
    except Exception:  # noqa: BLE001 - best effort; the transport check below still applies
        pass


def install_cpu_group_backend() -> None:
    """vLLM (0.31.0) creates every GroupCoordinator control group with the hard-coded backend "gloo" (``new_group(ranks, backend="gloo")`` in
    ``vllm.distributed.parallel_state``), and gloo does not rendezvous between the Linux and macOS PyTorch builds. There is no public vLLM setting for
    that backend, so this wrapper (installed from the platform plugin, no vLLM source modified) substitutes ``VLLM_CPU_GROUP_BACKEND`` (default
    "boltccl", i.e. vllm-boltccl's own ProcessGroup) for exactly those calls: the caller must be vllm.distributed.parallel_state and the requested backend
    must be "gloo". Every other ``new_group`` call, in vLLM or elsewhere, is untouched. ``VLLM_CPU_GROUP_BACKEND=gloo`` disables it."""
    import torch.distributed as dist

    backend = os.environ.get("VLLM_CPU_GROUP_BACKEND", "boltccl")
    if backend == "gloo" or getattr(dist.new_group, "_vllm_boltccl_wrapped", False):
        return
    real = dist.new_group

    def new_group(*args, **kwargs):
        if kwargs.get("backend") == "gloo" and sys._getframe(1).f_globals.get("__name__") == "vllm.distributed.parallel_state":
            kwargs["backend"] = backend
        return real(*args, **kwargs)

    new_group._vllm_boltccl_wrapped = True
    new_group.__wrapped__ = real
    dist.new_group = new_group


def _base_kind() -> str:
    forced = os.environ.get("VLLM_BOLTCCL_PLATFORM")
    if forced in ("cpu", "cuda"):
        return forced
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def boltccl_platform_plugin() -> str | None:
    if os.environ.get("VLLM_BOLTCCL_ENABLE", "0") in ("", "0"):
        return None
    from . import backends

    metal = backends.select_backend() == "metal"

    def setup() -> None:
        from ._backend import register_backend

        if metal:
            # First, and before anything that can fail: vllm-metal must already be pointed at vllm-boltccl when the setup fails (see _fail_closed_for_metal).
            backends.set_metal_hooks()
        register_backend()  # the "boltccl" c10d backend
        _check_vllm_version()
        if metal:
            backends.configure_metal_environment()
        else:
            # Control groups: gloo does not rendezvous between Linux and macOS PyTorch builds and vLLM hard-codes it (see install_cpu_group_backend).
            os.environ.setdefault("VLLM_CPU_GROUP_BACKEND", "boltccl")
        install_cpu_group_backend()
        from . import diagnostics

        diagnostics.start_pg_trace()

    _guarded_setup(setup)
    if metal:
        if _setup_error is not None:
            _fail_closed_for_metal(_setup_error)
        # vllm-metal owns MetalPlatform. Two out-of-tree platform plugins cannot both be active, so DECLINE here and only attach as a
        # transport provider through vllm-metal's generic hooks.
        return None
    return "vllm_boltccl.platform.BoltcclCudaPlatform" if _base_kind() == "cuda" else "vllm_boltccl.platform.BoltcclCpuPlatform"


_COMM = "vllm_boltccl.communicator.BOLTCCLDeviceCommunicator"


def _use_boltccl_worker(vllm_config, default_cls: str, boltccl_cls: str) -> None:
    """Swap the platform's default worker for its thin BoltCCL subclass (heterogeneous KV-layout agreement, CPU PP buffer); a user-chosen worker class is left alone."""
    pc = vllm_config.parallel_config
    if pc.worker_cls == default_cls and os.environ.get("VLLM_BOLTCCL_WORKER", "1") not in ("", "0"):
        pc.worker_cls = boltccl_cls


def _prepare_platform(kind: str) -> None:
    """Runs when vLLM resolves the platform class (outside the plugin probe, so what is raised here reaches the user): a deferred setup failure, a
    known-incompatible vLLM or a missing mandatory vLLM platform interface stops here with a message."""
    if _setup_error is not None:
        raise _setup_error
    # Only the platform class is checked here: the rest needs vLLM's distributed layer, which cannot be imported while the platform is being resolved, and the
    # pipeline transport policy probes a vLLM submodule; both run in check_and_update_config, once the platform exists and before any worker is started.
    compat.require_capabilities(kind, groups=("platform",))


def __getattr__(name):
    # Define the platform classes lazily: importing vLLM's platform modules at plugin-discovery time would itself try to
    # resolve current_platform.
    if name == "BoltcclCudaPlatform":
        _prepare_platform("cuda")
        from vllm.platforms.cuda import CudaPlatform

        class BoltcclCudaPlatform(CudaPlatform):
            dist_backend = "boltccl"

            @classmethod
            def check_and_update_config(cls, vllm_config) -> None:
                compat.require_capabilities("cuda", groups=("runtime",))
                compat.apply_pp_transport_policy(os.environ)
                super().check_and_update_config(vllm_config)
                _use_boltccl_worker(vllm_config, "vllm.v1.worker.gpu_worker.Worker", "vllm_boltccl.worker_cuda.BoltcclGpuWorker")

            @classmethod
            def get_device_communicator_cls(cls) -> str:
                return _COMM

        BoltcclCudaPlatform.__module__ = __name__
        globals()[name] = BoltcclCudaPlatform
        return BoltcclCudaPlatform
    if name == "BoltcclCpuPlatform":
        _prepare_platform("cpu")
        from vllm.platforms.cpu import CpuPlatform

        class BoltcclCpuPlatform(CpuPlatform):
            dist_backend = "boltccl"

            @classmethod
            def check_and_update_config(cls, vllm_config) -> None:
                compat.require_capabilities("cpu", groups=("runtime",))
                compat.apply_pp_transport_policy(os.environ)
                super().check_and_update_config(vllm_config)
                _use_boltccl_worker(vllm_config, "vllm.v1.worker.cpu_worker.CPUWorker", "vllm_boltccl.worker_cpu.BoltcclCpuWorker")

            @classmethod
            def get_device_communicator_cls(cls) -> str:
                return _COMM

        BoltcclCpuPlatform.__module__ = __name__
        globals()[name] = BoltcclCpuPlatform
        return BoltcclCpuPlatform
    raise AttributeError(name)
