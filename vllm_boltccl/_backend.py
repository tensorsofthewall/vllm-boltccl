"""Registration of vllm-boltccl's own "boltccl" c10d backend (native module ``vllm_boltccl._C``).

``VLLM_BOLTCCL_PROCESS_GROUP=native`` (default) uses it. ``VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl`` is an optional compatibility mode that uses the separately
installed torch-boltccl package's backend instead; vllm-boltccl never requires that package.
"""
import os
import re

import torch
import torch.distributed as dist

BACKEND_NAME = "boltccl"
SUPPORTED_C_ABI = (2,)
TESTED_WIRE_PROTOCOL = (4,)
MODES = ("native", "torch-boltccl")
_registered_native = False  # True once this module registered its own backend in this process


def mode() -> str:
    value = os.environ.get("VLLM_BOLTCCL_PROCESS_GROUP", "native").lower()
    if value not in MODES:
        raise ValueError(f"VLLM_BOLTCCL_PROCESS_GROUP must be one of {MODES}, got {value!r}")
    return value


def _series(version: str) -> str:
    m = re.match(r"(\d+)\.(\d+)", version)
    return f"{m.group(1)}.{m.group(2)}" if m else version


def _load_native():
    from . import _C

    built, running = _series(_C.built_with_torch()), _series(torch.__version__)
    if built != running and os.environ.get("VLLM_BOLTCCL_ALLOW_TORCH_MISMATCH") != "1":
        raise ImportError(
            f"vllm-boltccl's native module was compiled against torch {_C.built_with_torch()} but torch {torch.__version__} is installed; the extension links "
            f"torch's C++ ABI, which is only stable within one minor series ({built} != {running}). Install the vllm-boltccl build for this torch "
            "(VLLM_BOLTCCL_ALLOW_TORCH_MISMATCH=1 skips this check at your own risk).")
    if _C.built_c_abi_version() not in SUPPORTED_C_ABI or _C.c_abi_version() != _C.built_c_abi_version():
        raise ImportError(
            f"vllm-boltccl supports libboltccl C ABI {list(SUPPORTED_C_ABI)}; this build was compiled against {_C.built_c_abi_version()} and links {_C.c_abi_version()}")
    if _C.wire_protocol_version() not in TESTED_WIRE_PROTOCOL:
        import warnings

        warnings.warn(f"vllm-boltccl was built against libboltccl wire protocol {_C.wire_protocol_version()}; only {list(TESTED_WIRE_PROTOCOL)} is tested", stacklevel=2)
    return _C


def register_backend() -> None:
    """Make ``backend="boltccl"`` available to torch.distributed. Idempotent. In the torch-boltccl mode an already-registered "boltccl" is used as is; in the native mode a "boltccl" registered by another
    provider (for example torch-boltccl imported first in this process) is refused instead of silently replacing this package's backend."""
    global _registered_native
    if BACKEND_NAME in dist.Backend.backend_list:
        if mode() == "native" and not _registered_native:
            raise RuntimeError(
                'vllm-boltccl: a c10d backend named "boltccl" was already registered in this process by another provider (torch-boltccl imported first?). '
                "Only one provider can own the name. Import torch-boltccl in a different process, or set VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl to use its backend deliberately.")
        return
    if mode() == "native":
        from . import lifecycle

        lifecycle.install()
    if mode() == "torch-boltccl":
        try:
            import torch_boltccl  # noqa: F401  (optional compatibility mode; registers "boltccl" itself)
        except ImportError as e:
            raise ImportError("VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl needs the torch-boltccl package, which is not installed") from e
        return
    native = _load_native()
    from . import lifecycle

    def create_backend(store, rank, world_size, timeout):
        backend = native.create_backend(store, rank, world_size, timeout)
        lifecycle.note("group_created", rank=rank, world_size=world_size)  # evidence only: no reference to the group is kept
        return backend

    dist.Backend.register_backend(BACKEND_NAME, create_backend, devices=[d for d in ("cpu", "cuda") if native.compiled_features().get(d)])
    _registered_native = True


def op_stats() -> dict:
    """{operation: {"count", "bytes"}} submitted to libboltccl by this process's native backend (empty in the torch-boltccl compatibility mode)."""
    return dict(_load_native().op_stats()) if mode() == "native" else {}


def reset_op_stats() -> None:
    if mode() == "native":
        _load_native().reset_op_stats()


def info() -> dict:
    """Versions of every layer of this installation (``python -m vllm_boltccl.info``)."""
    import platform

    from . import __version__

    native = _load_native()
    return {
        "vllm_boltccl": __version__,
        "location": os.path.dirname(os.path.abspath(__file__)),
        "torch_running": torch.__version__,
        "torch_built_with": native.built_with_torch(),
        "libboltccl": native.runtime_version(),
        "core": "native" if native.core_has_native() else "tcp",
        "c_abi": native.c_abi_version(),
        "wire_protocol": native.wire_protocol_version(),
        "devices": [d for d, ok in dict(native.compiled_features()).items() if ok],
        "process_group": mode(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "backend": BACKEND_NAME,
        "registered": BACKEND_NAME in dist.Backend.backend_list,
    }
