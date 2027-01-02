"""The one place that knows which vLLM versions vllm-boltccl has been checked against and which vLLM interfaces it needs.

The policy (docs/reference/framework-compatibility.md has the interface table behind it):

* ``VALIDATED_VLLM``: versions actually run end to end (CUDA + CPU pipeline over the Thunderbolt link). Only these are claimed as tested (runtime validation).
* ``SOURCE_AUDITED_VLLM``: versions whose sources were read against the interfaces below but that have not been run yet (source-audited API compatibility,
  which is NOT runtime validation).
* ``BEST_EFFORT_RANGE``: the declared best-effort range (lower bound inclusive, upper bound exclusive): the span between the lowest validated and the highest
  audited version, plus nothing else. It is a declaration of what the packaging and the start-up note cover, not evidence: versions inside it that are neither
  validated nor audited were not run and were not audited individually (similar endpoint interfaces do not establish them), and a version outside it is
  best-effort too, with a stronger note. An untested version is not treated as incompatible.
* ``KNOWN_INCOMPATIBLE_VLLM``: versions that must be refused (version -> reason). Empty: none is known.

Nothing here decides by the version number alone whether the package works. What it needs from vLLM is checked by capability (``missing_capabilities``),
and a missing mandatory capability is a hard error that names the capability and the vLLM version found. This module never imports vLLM at import time (it is
reached while vLLM resolves its platform, where importing vLLM again would recurse); the capability checks import it lazily.
"""
import importlib.metadata
import inspect
import re
import warnings

VALIDATED_VLLM = ("0.31.0",)
SOURCE_AUDITED_VLLM = ("0.36.0",)
BEST_EFFORT_RANGE = ((0, 31, 0), (0, 37, 0))  # [lower, upper): declared best-effort range (not validation)
KNOWN_INCOMPATIBLE_VLLM: dict = {}

DOCS = "docs/reference/framework-compatibility.md"


class VllmCapabilityError(RuntimeError):
    """A vLLM interface this package needs is missing (or a known-incompatible vLLM is installed). Raised where vLLM does not swallow it."""


class VllmVersionNote(UserWarning):
    """Informative, one-time: the installed vLLM is not one of the validated versions. Not an error."""


def parse_version(text: str):
    """(major, minor, patch) of a vLLM version string ('0.36.0', '0.36.0.post1', '0.37.1rc1+cu130'), or None."""
    m = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)) if m else None


def installed_version():
    """The installed vLLM version from package metadata (no import), or None when vLLM is not installed."""
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None


def classify(version):
    """One of: 'not-installed', 'known-incompatible', 'validated', 'source-audited', 'untested-in-range', 'outside-range'."""
    if version is None:
        return "not-installed"
    base = version.split("+")[0]
    if base in KNOWN_INCOMPATIBLE_VLLM:
        return "known-incompatible"
    if base in VALIDATED_VLLM:
        return "validated"
    if base in SOURCE_AUDITED_VLLM:
        return "source-audited"
    parsed = parse_version(base)
    if parsed is not None and BEST_EFFORT_RANGE[0] <= parsed < BEST_EFFORT_RANGE[1]:
        return "untested-in-range"
    return "outside-range"


def describe(version) -> str:
    """One sentence on where ``version`` stands (used in the one-time note and in error messages)."""
    status = classify(version)
    lo, hi = (".".join(map(str, BEST_EFFORT_RANGE[0])), ".".join(map(str, BEST_EFFORT_RANGE[1])))
    if status == "validated":
        return f"vLLM {version} is a validated version"
    if status == "source-audited":
        return (f"vLLM {version} was read against the interfaces vllm-boltccl uses (source-audited API compatibility) but has not been run with it (no runtime validation); "
                f"validated: {', '.join(VALIDATED_VLLM)}")
    if status == "untested-in-range":
        return (f"vLLM {version} is inside the declared best-effort range (>={lo},<{hi}) but was neither run nor audited individually, so nothing is established for it; "
                f"validated: {', '.join(VALIDATED_VLLM)}")
    if status == "outside-range":
        return (f"vLLM {version} is outside the declared best-effort range (>={lo},<{hi}); it is used on a best-effort basis if every required interface "
                f"is present; validated: {', '.join(VALIDATED_VLLM)}")
    if status == "known-incompatible":
        return f"vLLM {version} is known to be incompatible: {KNOWN_INCOMPATIBLE_VLLM[version.split('+')[0]]}"
    return "vLLM is not installed"


_noted = False


def note_version() -> None:
    """Warn once per process, informatively, when the installed vLLM is not a validated version. A known-incompatible version raises instead."""
    global _noted
    version = installed_version()
    status = classify(version)
    if status == "known-incompatible":
        raise VllmCapabilityError(f"vllm-boltccl: {describe(version)} (see {DOCS})")
    if status in ("validated", "not-installed") or _noted:
        return
    _noted = True
    warnings.warn(f"vllm-boltccl: {describe(version)}. Required vLLM interfaces are checked when the platform is created; "
                  f"see {DOCS} for what was checked.", VllmVersionNote, stacklevel=3)


# ---- capability detection (lazy: imports vLLM modules) ---------------------------------------------------------------------------------------

def _need(missing, what, ok):
    if not ok:
        missing.append(what)
    return ok


def _import(missing, module, *names):
    """Import ``module`` and return it when it has every name in ``names``; otherwise record what is missing and return None."""
    try:
        mod = __import__(module, fromlist=["_"])
    except Exception as e:  # noqa: BLE001 - any import failure is a missing capability, reported with its cause
        missing.append(f"module {module} (import failed: {type(e).__name__}: {e})")
        return None
    absent = [n for n in names if not hasattr(mod, n)]
    for n in absent:
        missing.append(f"{module}.{n}")
    return None if absent else mod


def _params(fn):
    try:
        return set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return set()


def missing_capabilities(kind: str = "cuda", groups=("platform", "runtime")) -> list:
    """What vllm-boltccl requires of the installed vLLM and does not find, as human-readable strings (empty: all present). ``kind`` is 'cuda' or 'cpu'.

    Two groups, because they can be checked at different times. ``platform``: the base platform class (light: what vLLM's own platform resolution imports anyway).
    ``runtime``: the distributed layer, the device-communicator base and the worker class; importing those while vLLM is still resolving its platform would
    recurse into that resolution, so they are checked once the platform exists (in ``check_and_update_config``)."""
    missing: list = []
    if "platform" in groups:
        module, cls_name = (("vllm.platforms.cuda", "CudaPlatform") if kind == "cuda" else ("vllm.platforms.cpu", "CpuPlatform"))
        plat = _import(missing, module, cls_name)
        if plat is not None:
            p = getattr(plat, cls_name)
            _need(missing, f"{cls_name}.check_and_update_config", callable(getattr(p, "check_and_update_config", None)))
            _need(missing, f"{cls_name}.get_device_communicator_cls", callable(getattr(p, "get_device_communicator_cls", None)))
            _need(missing, f"{cls_name}.dist_backend", hasattr(p, "dist_backend"))
    if "runtime" in groups:
        pstate = _import(missing, "vllm.distributed.parallel_state", "GroupCoordinator", "TensorMetadata", "_split_tensor_dict")
        if pstate is not None:
            gc = pstate.GroupCoordinator
            for name in ("send_tensor_dict", "recv_tensor_dict", "isend_tensor_dict", "irecv_tensor_dict"):
                _need(missing, f"GroupCoordinator.{name}", hasattr(gc, name))
        _import(missing, "vllm.distributed", "get_pp_group")
        base = _import(missing, "vllm.distributed.device_communicators.base_device_communicator", "DeviceCommunicatorBase")
        if base is not None:
            cls = base.DeviceCommunicatorBase
            for name in ("all_reduce", "all_gather", "send", "recv", "broadcast"):
                _need(missing, f"DeviceCommunicatorBase.{name}", callable(getattr(cls, name, None)))
            ctor = _params(cls.__init__)
            for p in ("cpu_group", "device", "device_group", "unique_name"):
                _need(missing, f"DeviceCommunicatorBase.__init__ parameter {p}", p in ctor)
        worker_module, worker_cls = (("vllm.v1.worker.gpu_worker", "Worker") if kind == "cuda" else ("vllm.v1.worker.cpu_worker", "CPUWorker"))
        wk = _import(missing, worker_module, worker_cls)
        if wk is not None:
            w = getattr(wk, worker_cls)
            for name in ("get_supported_kv_cache_layouts", "execute_model", "shutdown"):
                _need(missing, f"{worker_cls}.{name}", callable(getattr(w, name, None)))
    return missing


def require_capabilities(kind: str = "cuda", groups=("platform", "runtime")) -> None:
    """Raise VllmCapabilityError naming every missing mandatory capability and the vLLM version found; a known-incompatible version raises first."""
    version = installed_version()
    if classify(version) == "known-incompatible":
        raise VllmCapabilityError(f"vllm-boltccl: {describe(version)} (see {DOCS})")
    missing = missing_capabilities(kind, groups)
    if missing:
        raise VllmCapabilityError(
            f"vllm-boltccl: the installed vLLM ({version or 'unknown version'}) lacks what the {kind} platform needs: " + "; ".join(missing)
            + f". {describe(version)}. Use a vLLM version listed in {DOCS}, or report the missing interface.")


def import_vllm_symbols(module: str, *names):
    """``from module import names`` with a clear error: used by the modules that subclass vLLM classes (communicator, workers)."""
    missing: list = []
    mod = _import(missing, module, *names)
    if mod is None:
        raise VllmCapabilityError(f"vllm-boltccl: vLLM {installed_version() or '(not installed: install vllm-boltccl[engine] or vLLM itself)'} "
                                  f"lacks a required interface: {'; '.join(missing)} (see {DOCS})")
    return tuple(getattr(mod, n) for n in names) if len(names) != 1 else getattr(mod, names[0])


# ---- heterogeneous pipelines (a Metal peer needs the V1 model runner's hook points) -----------------------------------------------------------

def row_order_hooks_missing(runner) -> list:
    """What the Metal row-order protocol needs from the model runner: a ``sync_and_gather_intermediate_tensors`` to wrap and a persistent
    ``input_batch`` with ``req_ids`` and ``num_reqs`` (the V1 runner). The V2 runner of vLLM 0.34 and later has neither."""
    missing = []
    if not callable(getattr(runner, "sync_and_gather_intermediate_tensors", None)):
        missing.append("model_runner.sync_and_gather_intermediate_tensors")
    batch = getattr(runner, "input_batch", None)
    for attr in ("req_ids", "num_reqs"):
        if not hasattr(batch, attr):
            missing.append(f"model_runner.input_batch.{attr}")
    return missing


def require_row_order_hooks(runner) -> None:
    missing = row_order_hooks_missing(runner)
    if missing:
        raise VllmCapabilityError(
            f"vllm-boltccl: a CUDA or CPU stage paired with a Metal (vllm-metal) stage needs vLLM's V1 model runner, and this vLLM ({installed_version()}) "
            f"does not provide: {', '.join(missing)}. CUDA-Metal pipeline parallelism is currently incompatible with this integration on vLLM 0.34 and later: "
            "vLLM removed the V1 runner in 0.34 (upstream PR #63373), and its V2 runner expects every pipeline rank to take part in a sampled-token broadcast that the vllm-metal "
            "integration does not implement yet (it needs integration work, it is not a limit of heterogeneous pipelines). Use vLLM 0.31.0 with VLLM_USE_V2_MODEL_RUNNER=0 on both hosts for the CUDA/CPU and Metal "
            f"pairing (see {DOCS}); a CUDA-CUDA or CUDA-CPU pipeline does not need this.")


# ---- pipeline transport selection (vLLM 0.36 and later) --------------------------------------------------------------------------------------

def apply_pp_transport_policy(environ) -> None:
    """vLLM 0.36 moves pipeline activations with CUDA copy engines (``VLLM_PP_TRANSPORT=auto`` tries them on CUDA), which bypasses the device group this
    package provides and, on a heterogeneous pair, runs a collective the other rank never enters. Select the device-group transport ("nccl" in vLLM's
    naming: send/recv through the pipeline group's own backend, here BoltCCL) unless the user chose it already; refuse ``copy_engine``. A vLLM without the
    variable is left untouched."""
    import importlib.util

    try:
        present = importlib.util.find_spec("vllm.distributed.pp_transport") is not None
    except (ImportError, ValueError):
        present = False
    if not present:
        return
    value = environ.get("VLLM_PP_TRANSPORT", "")
    if value == "copy_engine":
        raise VllmCapabilityError(
            "vllm-boltccl: VLLM_PP_TRANSPORT=copy_engine moves pipeline activations with CUDA copy engines, which bypasses the BoltCCL device group; "
            "unset it (vllm-boltccl selects the device-group transport, VLLM_PP_TRANSPORT=nccl) or set it to nccl.")
    if value in ("", "auto"):
        environ["VLLM_PP_TRANSPORT"] = "nccl"
