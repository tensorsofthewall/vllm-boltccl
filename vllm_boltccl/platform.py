"""vLLM platform plugin: the CUDA / CPU platform the host would pick anyway, with exactly two behavioral differences:
the distributed backend is "boltccl" and the device communicator class is BOLTCCLDeviceCommunicator.

Selected through vLLM's public `vllm.platform_plugins` entry point; active only when VLLM_BOLTCCL_ENABLE=1 (so installing the
package changes nothing by default). Nothing from the base platforms (workers, attention backends, kernels) is copied.
VLLM_BOLTCCL_PLATFORM=cpu|cuda forces the base platform (default: cuda when a CUDA device exists, else cpu).
"""
import os
import sys

# The vLLM version this package is validated against (0.30.0 was validated for 0.2.0rc1 and is historical). Other versions are used at the user's risk and warn once.
SUPPORTED_VLLM = ("0.31.0",)


def _check_vllm_version() -> None:
    """Warn once on an unvalidated vLLM. Uses package metadata, not ``import vllm``: this runs inside vLLM's platform resolution and must not trigger it again."""
    import importlib.metadata as md
    import warnings

    try:
        v = md.version("vllm")
    except md.PackageNotFoundError:
        return
    if v.split("+")[0] not in SUPPORTED_VLLM:
        warnings.warn(f"vllm-boltccl was validated with vLLM {SUPPORTED_VLLM}; found {v}", RuntimeWarning, stacklevel=2)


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

    if backends.select_backend() == "metal":
        # vllm-metal owns MetalPlatform. Two out-of-tree platform plugins cannot both be active, so DECLINE here and only attach as a
        # transport provider through vllm-metal's generic hooks.
        from ._backend import register_backend

        register_backend()
        _check_vllm_version()
        backends.configure_metal_environment()
        install_cpu_group_backend()
        from . import diagnostics

        diagnostics.start_pg_trace()
        return None
    from ._backend import register_backend

    register_backend()  # the "boltccl" c10d backend

    _check_vllm_version()
    # Control groups: gloo does not rendezvous between Linux and macOS PyTorch builds and vLLM hard-codes it (see install_cpu_group_backend).
    os.environ.setdefault("VLLM_CPU_GROUP_BACKEND", "boltccl")
    install_cpu_group_backend()
    from . import diagnostics

    diagnostics.start_pg_trace()

    return "vllm_boltccl.platform.BoltcclCudaPlatform" if _base_kind() == "cuda" else "vllm_boltccl.platform.BoltcclCpuPlatform"


_COMM = "vllm_boltccl.communicator.BOLTCCLDeviceCommunicator"


def _use_boltccl_worker(vllm_config, default_cls: str, boltccl_cls: str) -> None:
    """Swap the platform's default worker for its thin BoltCCL subclass (heterogeneous KV-layout agreement, CPU PP buffer); a user-chosen worker class is left alone."""
    pc = vllm_config.parallel_config
    if pc.worker_cls == default_cls and os.environ.get("VLLM_BOLTCCL_WORKER", "1") not in ("", "0"):
        pc.worker_cls = boltccl_cls


def __getattr__(name):
    # Define the platform classes lazily: importing vLLM's platform modules at plugin-discovery time would itself try to
    # resolve current_platform.
    if name == "BoltcclCudaPlatform":
        from vllm.platforms.cuda import CudaPlatform

        class BoltcclCudaPlatform(CudaPlatform):
            dist_backend = "boltccl"

            @classmethod
            def check_and_update_config(cls, vllm_config) -> None:
                super().check_and_update_config(vllm_config)
                _use_boltccl_worker(vllm_config, "vllm.v1.worker.gpu_worker.Worker", "vllm_boltccl.worker_cuda.BoltcclGpuWorker")

            @classmethod
            def get_device_communicator_cls(cls) -> str:
                return _COMM

        BoltcclCudaPlatform.__module__ = __name__
        globals()[name] = BoltcclCudaPlatform
        return BoltcclCudaPlatform
    if name == "BoltcclCpuPlatform":
        from vllm.platforms.cpu import CpuPlatform

        class BoltcclCpuPlatform(CpuPlatform):
            dist_backend = "boltccl"

            @classmethod
            def check_and_update_config(cls, vllm_config) -> None:
                super().check_and_update_config(vllm_config)
                _use_boltccl_worker(vllm_config, "vllm.v1.worker.cpu_worker.CPUWorker", "vllm_boltccl.worker_cpu.BoltcclCpuWorker")

            @classmethod
            def get_device_communicator_cls(cls) -> str:
                return _COMM

        BoltcclCpuPlatform.__module__ = __name__
        globals()[name] = BoltcclCpuPlatform
        return BoltcclCpuPlatform
    raise AttributeError(name)
