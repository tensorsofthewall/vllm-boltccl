"""Registration of vllm-boltccl's own "boltccl" c10d backend (native module ``vllm_boltccl._C``).

``VLLM_BOLTCCL_PROCESS_GROUP=native`` (default) uses it. ``VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl`` is an optional compatibility mode that uses the separately
installed torch-boltccl package's backend instead; vllm-boltccl never requires that package.
"""
import os
import re
import sys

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


NATIVE_TRANSPORT_MESSAGE = (
    "vllm-boltccl: BOLTCCL_TRANSPORT=native is not available: vllm-boltccl is TCP-only in this release (its bundled BoltCCL is built without the native RDMA "
    "transport). Native RDMA is available through torch-boltccl and exo-boltccl. To run vLLM over TCP, unset BOLTCCL_TRANSPORT or set BOLTCCL_TRANSPORT=tcp. "
    "vllm-boltccl never falls back to TCP on its own when native was requested.")


def refuse_native_transport(environ=None) -> None:
    """vllm-boltccl is TCP-only: an explicit native request is an error (NotImplementedError), raised here before any native call or network bootstrap.
    The core reads BOLTCCL_TRANSPORT as tcp, auto, native or unset; auto and unset use TCP when the core has no native transport."""
    value = (os.environ if environ is None else environ).get("BOLTCCL_TRANSPORT", "")
    if value.strip().lower() == "native":
        raise NotImplementedError(NATIVE_TRANSPORT_MESSAGE)


def _tcp_only_for_torch_boltccl(environ=None) -> None:
    """In the torch-boltccl mode the core may be native-capable (a torch-boltccl wheel can carry one), where an unset or ``auto`` BOLTCCL_TRANSPORT lets it pick native
    RDMA. vllm-boltccl is TCP-only in this release, so native is refused and TCP is selected explicitly; the TCP-only core is requested as well."""
    environ = os.environ if environ is None else environ
    refuse_native_transport(environ)
    if environ.get("TORCH_BOLTCCL_CORE", "") == "native":
        raise NotImplementedError("vllm-boltccl: TORCH_BOLTCCL_CORE=native selects torch-boltccl's native core; " + NATIVE_TRANSPORT_MESSAGE.split(": ", 1)[1])
    if environ.get("BOLTCCL_TRANSPORT", "") in ("", "auto"):
        environ["BOLTCCL_TRANSPORT"] = "tcp"
    environ.setdefault("TORCH_BOLTCCL_CORE", "tcp")


def _build_info():
    """The ``_build_info`` module ``setup.py`` writes next to the extension (the torch version it was built against), or None for a build that predates it."""
    try:
        from . import _build_info

        return _build_info
    except ImportError:
        return None


def _check_torch_series_before_loading(allow: bool) -> None:
    """Compare the torch this binary was built for with the running one BEFORE the extension is imported: a binary built for another torch minor series can fail at load
    with undefined symbols, or worse, load and misbehave. Never loads a known-mismatched extension."""
    info = _build_info()
    if info is None:
        return
    built, running = _series(info.BUILT_WITH_TORCH), _series(torch.__version__)
    if built != running and not allow:
        raise ImportError(
            f"vllm-boltccl's native module was built for torch {info.BUILT_WITH_TORCH} (series {built}) but torch {torch.__version__} (series {running}) is installed; "
            "the extension links torch's C++ ABI, which is only stable within one minor series, so it was NOT loaded. Either install the vllm-boltccl build for this "
            f"torch, or rebuild it against the torch you have without replacing it: BOLTCCL_ROOT=<boltccl prefix> uv pip install --no-build-isolation --no-deps . "
            "(docs/getting-started/install.md, 'Build against your installed PyTorch'). VLLM_BOLTCCL_ALLOW_TORCH_MISMATCH=1 skips this check at your own risk.")


def _load_native():
    allow = os.environ.get("VLLM_BOLTCCL_ALLOW_TORCH_MISMATCH") == "1"
    _check_torch_series_before_loading(allow)
    from . import _C

    built, running = _series(_C.built_with_torch()), _series(torch.__version__)
    if built != running and not allow:
        raise ImportError(
            f"vllm-boltccl's native module was compiled against torch {_C.built_with_torch()} but torch {torch.__version__} is installed; the extension links "
            f"torch's C++ ABI, which is only stable within one minor series ({built} != {running}). Install the vllm-boltccl build for this torch, or rebuild it "
            "against the installed one (docs/getting-started/install.md); VLLM_BOLTCCL_ALLOW_TORCH_MISMATCH=1 skips this check at your own risk.")
    if _C.built_c_abi_version() not in SUPPORTED_C_ABI or _C.c_abi_version() != _C.built_c_abi_version():
        raise ImportError(
            f"vllm-boltccl supports libboltccl C ABI {list(SUPPORTED_C_ABI)}; this build was compiled against {_C.built_c_abi_version()} and links {_C.c_abi_version()}")
    if _C.wire_protocol_version() not in TESTED_WIRE_PROTOCOL:
        import warnings

        warnings.warn(f"vllm-boltccl was built against libboltccl wire protocol {_C.wire_protocol_version()}; only {list(TESTED_WIRE_PROTOCOL)} is tested", stacklevel=2)
    return _C


def _torch_boltccl_owns_backend() -> bool:
    """True when the real torch_boltccl package registered the "boltccl" backend in this process (its own ``_registered_here`` record)."""
    mod = sys.modules.get("torch_boltccl")
    return bool(mod is not None and getattr(mod, "BACKEND_NAME", None) == BACKEND_NAME and getattr(mod, "_registered_here", False) is True)


def _foreign_provider_error(reason: str) -> RuntimeError:
    return RuntimeError(
        f'vllm-boltccl: a c10d backend named "boltccl" is already registered in this process and {reason}. Only one provider can own the name. '
        "Use one BoltCCL provider per process: import torch-boltccl in a different process, or set VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl to use its backend deliberately "
        "(it must then be the real torch_boltccl package).")


def register_backend() -> None:
    """Make ``backend="boltccl"`` available to torch.distributed. Idempotent.

    native mode (default): this package registers its own backend; a "boltccl" registered by anything else (torch-boltccl imported first, or a foreign provider) is refused.
    torch-boltccl mode: the backend must be provided by the real ``torch_boltccl`` package (imported here if needed); a "boltccl" owned by a different provider, including
    this package's own native module, is refused. Either mode is TCP-only: an explicit BOLTCCL_TRANSPORT=native is refused (NotImplementedError)."""
    global _registered_native
    if mode() == "torch-boltccl":
        _tcp_only_for_torch_boltccl()
        if BACKEND_NAME in dist.Backend.backend_list:
            if not _torch_boltccl_owns_backend():
                raise _foreign_provider_error(
                    "was not registered by the torch_boltccl package (" + ("by this package's native module" if _registered_native else "by another provider") + ")")
            return
        try:
            import torch_boltccl  # noqa: F401  (optional compatibility mode; registers "boltccl" itself)
        except ImportError as e:
            raise ImportError("VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl needs the torch-boltccl package, which is not installed or could not be imported: " + str(e)) from e
        if not _torch_boltccl_owns_backend():
            raise _foreign_provider_error("the torch_boltccl package did not register it")
        return
    if BACKEND_NAME in dist.Backend.backend_list:
        if not _registered_native:
            raise RuntimeError(
                'vllm-boltccl: a c10d backend named "boltccl" was already registered in this process by another provider (torch-boltccl imported first?). '
                "Only one provider can own the name. Import torch-boltccl in a different process, or set VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl to use its backend deliberately.")
        return
    from . import lifecycle

    lifecycle.install()
    native = _load_native()

    def create_backend(store, rank, world_size, timeout):
        refuse_native_transport()  # before any bootstrap: an explicit native request is an error, not a silent TCP group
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
