"""vLLM version classification, capability detection and the refusals, against stand-in vLLM modules (no vLLM install, no GPU, no native module needed)."""
import importlib
import importlib.util
import os
import subprocess
import sys
import types
import warnings

import pytest

from vllm_boltccl import _vllm_compat as compat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---- version model ---------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("version,status", [
    ("0.31.0", "validated"),
    ("0.31.0+cu130", "validated"),
    ("0.36.0", "source-audited"),
    ("0.33.2", "untested-in-range"),
    ("0.31.1", "untested-in-range"),
    ("0.36.1rc1", "untested-in-range"),
    ("0.30.0", "outside-range"),
    ("0.37.0", "outside-range"),
    ("1.0.0", "outside-range"),
    (None, "not-installed"),
])
def test_classify(version, status):
    assert compat.classify(version) == status


def test_an_untested_version_is_not_treated_as_incompatible():
    for v in ("0.33.2", "0.37.0", "0.30.0"):
        assert compat.classify(v) != "known-incompatible"
        assert "best-effort" in compat.describe(v) or "neither run nor audited" in compat.describe(v)


def test_the_validated_versions_are_only_the_ones_that_were_run():
    assert compat.VALIDATED_VLLM == ("0.31.0",)
    assert "0.36.0" in compat.SOURCE_AUDITED_VLLM and "0.36.0" not in compat.VALIDATED_VLLM
    assert "run" in compat.describe("0.36.0") and "not been run" in compat.describe("0.36.0")


def test_one_informative_note_for_an_unvalidated_version_and_none_for_a_validated_one(monkeypatch):
    monkeypatch.setattr(compat, "_noted", False)
    monkeypatch.setattr(compat, "installed_version", lambda: "0.31.0")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compat.note_version()  # validated: silent
    monkeypatch.setattr(compat, "installed_version", lambda: "0.36.0")
    with pytest.warns(compat.VllmVersionNote, match="source-audited") as record:
        compat.note_version()
        compat.note_version()  # once per process
    assert len(record) == 1
    assert not issubclass(compat.VllmVersionNote, RuntimeWarning)


def test_a_known_incompatible_version_is_a_hard_error(monkeypatch):
    monkeypatch.setitem(compat.KNOWN_INCOMPATIBLE_VLLM, "0.33.0", "test reason")
    monkeypatch.setattr(compat, "installed_version", lambda: "0.33.0")
    with pytest.raises(compat.VllmCapabilityError, match="0.33.0.*test reason"):
        compat.note_version()
    with pytest.raises(compat.VllmCapabilityError, match="test reason"):
        compat.require_capabilities("cuda")


def test_no_version_is_declared_known_incompatible_without_a_recorded_reason():
    assert all(isinstance(reason, str) and reason for reason in compat.KNOWN_INCOMPATIBLE_VLLM.values())


# ---- capability detection against stand-in modules --------------------------------------------------------------------------------------------

def _module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def _standin_vllm(monkeypatch, *, drop=(), extra_base_methods=False, omit_module=None):
    """Install stand-in vLLM modules carrying exactly the interface table of docs/reference/framework-compatibility.md. ``drop`` names 'Class.attr' entries to leave out."""
    class Base:
        def __init__(self, cpu_group, device=None, device_group=None, unique_name="", global_ranks=None, global_world_size=None, use_all2all=False): ...
        def all_reduce(self, x): ...
        def all_gather(self, x, dim=-1): ...
        def send(self, t, dst=None): ...
        def recv(self, size, dtype, src=None): ...
        def broadcast(self, t, src=0): ...

    class Coordinator:
        def send_tensor_dict(self): ...
        def recv_tensor_dict(self): ...
        def isend_tensor_dict(self): ...
        def irecv_tensor_dict(self): ...

    class Platform:
        dist_backend = ""

        @classmethod
        def check_and_update_config(cls, c): ...
        @classmethod
        def get_device_communicator_cls(cls): ...

    class Worker:
        def get_supported_kv_cache_layouts(self): ...
        def execute_model(self, s): ...
        def shutdown(self): ...

    if extra_base_methods:
        for n in ("update_mask", "allocate_combine_input", "combine_into_output", "supports_sharded_sequential_sampling", "retire_device_collectives",
                  "reduce_scatterv_into_output", "get_symmetric_memory_buffer", "all_to_all_single"):
            setattr(Base, n, lambda self, *a, **k: None)
    classes = {"Base": Base, "Coordinator": Coordinator, "Platform": Platform, "Worker": Worker}
    for item in drop:
        cls, attr = item.split(".")
        delattr(classes[cls], attr)
    mods = {
        "vllm": _module("vllm"),
        "vllm.distributed": _module("vllm.distributed", get_pp_group=lambda: None),
        "vllm.distributed.parallel_state": _module("vllm.distributed.parallel_state", GroupCoordinator=Coordinator, TensorMetadata=tuple, _split_tensor_dict=lambda d: d),
        "vllm.distributed.device_communicators": _module("vllm.distributed.device_communicators"),
        "vllm.distributed.device_communicators.base_device_communicator": _module("x", DeviceCommunicatorBase=Base),
        "vllm.platforms": _module("vllm.platforms"),
        "vllm.platforms.cuda": _module("vllm.platforms.cuda", CudaPlatform=Platform),
        "vllm.platforms.cpu": _module("vllm.platforms.cpu", CpuPlatform=Platform),
        "vllm.v1": _module("vllm.v1"),
        "vllm.v1.worker": _module("vllm.v1.worker"),
        "vllm.v1.worker.gpu_worker": _module("vllm.v1.worker.gpu_worker", Worker=Worker),
        "vllm.v1.worker.cpu_worker": _module("vllm.v1.worker.cpu_worker", CPUWorker=Worker),
    }
    mods.pop(omit_module, None)
    for name in [n for n in list(sys.modules) if n == "vllm" or n.startswith("vllm.")]:
        monkeypatch.delitem(sys.modules, name)
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return classes


@pytest.mark.parametrize("extra", [False, True], ids=["0.31.0-method-set", "0.36.0-method-set"])
@pytest.mark.parametrize("kind", ["cuda", "cpu"])
def test_both_base_class_generations_satisfy_the_requirements(monkeypatch, extra, kind):
    _standin_vllm(monkeypatch, extra_base_methods=extra)
    assert compat.missing_capabilities(kind) == []
    compat.require_capabilities(kind)


@pytest.mark.parametrize("drop,named", [
    (["Base.send"], "DeviceCommunicatorBase.send"),
    (["Coordinator.isend_tensor_dict"], "GroupCoordinator.isend_tensor_dict"),
    (["Platform.get_device_communicator_cls"], "get_device_communicator_cls"),
    (["Worker.get_supported_kv_cache_layouts"], "get_supported_kv_cache_layouts"),
])
def test_a_missing_mandatory_capability_is_a_hard_error_naming_it_and_the_version(monkeypatch, drop, named):
    _standin_vllm(monkeypatch, drop=drop)
    monkeypatch.setattr(compat, "installed_version", lambda: "9.9.9")
    with pytest.raises(compat.VllmCapabilityError) as e:
        compat.require_capabilities("cuda")
    assert named in str(e.value) and "9.9.9" in str(e.value)


def test_a_missing_module_is_reported_with_its_import_error(monkeypatch):
    _standin_vllm(monkeypatch, omit_module="vllm.v1.worker.gpu_worker")
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", None)  # import fails
    assert any("vllm.v1.worker.gpu_worker" in m for m in compat.missing_capabilities("cuda"))


def test_import_vllm_symbols_names_the_missing_symbol(monkeypatch):
    _standin_vllm(monkeypatch)
    assert compat.import_vllm_symbols("vllm.distributed", "get_pp_group")() is None
    with pytest.raises(compat.VllmCapabilityError, match="vllm.distributed.get_nothing"):
        compat.import_vllm_symbols("vllm.distributed", "get_nothing")


# ---- the Metal row-order requirement -----------------------------------------------------------------------------------------------------------

def test_row_order_hooks_need_the_v1_runner(monkeypatch):
    v1 = types.SimpleNamespace(sync_and_gather_intermediate_tensors=lambda *a: None, input_batch=types.SimpleNamespace(req_ids=[], num_reqs=0))
    assert compat.row_order_hooks_missing(v1) == []
    v2 = types.SimpleNamespace(pp_handler=object(), input_batch=None)
    monkeypatch.setattr(compat, "installed_version", lambda: "0.36.0")
    assert "model_runner.sync_and_gather_intermediate_tensors" in compat.row_order_hooks_missing(v2)
    with pytest.raises(compat.VllmCapabilityError, match=r"V1 model runner.*0\.36\.0.*sync_and_gather_intermediate_tensors"):
        compat.require_row_order_hooks(v2)


class _Worker:
    """What a worker does: the hetero mixin wraps it; the base execute_model is recorded."""

    def __init__(self, runner):
        self.model_runner = runner
        self.calls = []

    def get_supported_kv_cache_layouts(self):
        return ["LBNHC", "LBHNC"]

    def execute_model(self, scheduler_output):
        self.calls.append(scheduler_output)
        return "ran"


def _worker_class(monkeypatch, peer):
    """The mixin class over the stand-in worker, with the pipeline peer fixed."""
    _standin_vllm(monkeypatch)
    sys.modules["vllm.distributed"].get_pp_group = lambda: types.SimpleNamespace(
        world_size=2, is_first_rank=True, device_communicator=types.SimpleNamespace(peer_device_type=peer))
    import vllm_boltccl

    monkeypatch.setattr(vllm_boltccl, "worker", None, raising=False)
    monkeypatch.delitem(sys.modules, "vllm_boltccl.worker", raising=False)
    worker = importlib.import_module("vllm_boltccl.worker")  # bound to the stand-in vLLM modules
    monkeypatch.setitem(sys.modules, "vllm_boltccl.worker", worker)
    monkeypatch.setattr(vllm_boltccl, "worker", worker, raising=False)
    return type("W", (worker._HeteroLayouts, _Worker), {})


def test_a_non_metal_pipeline_peer_never_touches_the_runner_hook_points(monkeypatch):
    W = _worker_class(monkeypatch, "cpu")
    w = W(types.SimpleNamespace())  # a runner that has none of the V1 hook points (the V2 runner)
    assert w.execute_model("s") == "ran" and w.calls == ["s"]
    assert w.get_supported_kv_cache_layouts() == ["LBHNC"]


def test_a_metal_peer_without_the_v1_hook_points_is_refused_before_the_first_step(monkeypatch):
    W = _worker_class(monkeypatch, "metal")
    w = W(types.SimpleNamespace(pp_handler=object()))
    with pytest.raises(compat.VllmCapabilityError, match="V1 model runner"):
        w.get_supported_kv_cache_layouts()
    with pytest.raises(compat.VllmCapabilityError, match="V1 model runner"):
        w.execute_model("s")
    assert w.calls == []


# ---- the pipeline transport policy (vLLM 0.36 and later) ---------------------------------------------------------------------------------------

def test_pp_transport_defaults_to_the_device_group_and_refuses_copy_engines(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "vllm.distributed.pp_transport" else None)
    env = {}
    compat.apply_pp_transport_policy(env)
    assert env == {"VLLM_PP_TRANSPORT": "nccl"}
    env = {"VLLM_PP_TRANSPORT": "auto"}
    compat.apply_pp_transport_policy(env)
    assert env["VLLM_PP_TRANSPORT"] == "nccl"
    env = {"VLLM_PP_TRANSPORT": "nccl"}
    compat.apply_pp_transport_policy(env)
    assert env["VLLM_PP_TRANSPORT"] == "nccl"
    with pytest.raises(compat.VllmCapabilityError, match="copy_engine"):
        compat.apply_pp_transport_policy({"VLLM_PP_TRANSPORT": "copy_engine"})


def test_pp_transport_is_left_alone_on_a_vllm_without_the_setting(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    env = {}
    compat.apply_pp_transport_policy(env)
    assert env == {}


# ---- where the failure surfaces ----------------------------------------------------------------------------------------------------------------

def test_a_failed_setup_is_raised_when_the_platform_class_is_resolved(monkeypatch):
    from vllm_boltccl import platform

    monkeypatch.setattr(platform, "_setup_error", None)
    platform._guarded_setup(lambda: (_ for _ in ()).throw(RuntimeError("boom from setup")))
    assert isinstance(platform._setup_error, RuntimeError)
    with pytest.raises(RuntimeError, match="boom from setup"):
        platform.__getattr__("BoltcclCudaPlatform")
    with pytest.raises(RuntimeError, match="boom from setup"):
        platform.__getattr__("BoltcclCpuPlatform")


def test_a_failed_setup_stops_vllm_instead_of_falling_back_to_its_own_platform():
    """vLLM discards an exception raised while it probes the platform plugins and then silently uses its own CUDA/CPU platform (NCCL/gloo). Through vLLM's real
    resolver: the probe does not raise, the failure is logged, and it is raised when the platform class is resolved (which `import vllm` itself triggers)."""
    pytest.importorskip("vllm")
    code = "import vllm\nfrom vllm.platforms import current_platform\nprint('FELL-BACK-TO', type(current_platform).__name__)\n"
    env = dict(os.environ, VLLM_BOLTCCL_ENABLE="1", VLLM_BOLTCCL_PROCESS_GROUP="bogus", VLLM_BOLTCCL_PLATFORM="cpu", VLLM_PLUGINS="boltccl",
               PYTHONPATH=os.pathsep.join(p for p in (ROOT, os.environ.get("PYTHONPATH", "")) if p))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert out.returncode != 0 and "FELL-BACK-TO" not in out.stdout, out.stdout[-600:] + out.stderr[-600:]
    assert "ValueError: VLLM_BOLTCCL_PROCESS_GROUP must be one of" in out.stderr, out.stderr[-900:]
    assert "vllm-boltccl: setup failed" in out.stderr  # and it was said once at the probe
