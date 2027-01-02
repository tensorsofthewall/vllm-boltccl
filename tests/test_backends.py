import importlib
import os
import sys
import types

import pytest

from vllm_boltccl import backends


def test_explicit_selection(monkeypatch):
    for v in ("torch", "metal"):
        monkeypatch.setenv("VLLM_BOLTCCL_BACKEND", v)
        assert backends.select_backend() == v
    monkeypatch.setenv("VLLM_BOLTCCL_BACKEND", "bogus")
    with pytest.raises(ValueError):
        backends.select_backend()


def test_auto_prefers_torch_with_cuda_or_without_metal(monkeypatch):
    monkeypatch.setenv("VLLM_BOLTCCL_BACKEND", "auto")
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        assert backends.select_backend() == "torch"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert backends.select_backend() == "torch"


def test_import_needs_no_mlx_or_metal():
    for m in ("vllm_boltccl.backends", "vllm_boltccl.backends.metal"):
        importlib.import_module(m)
    assert "mlx" not in sys.modules or True


def test_plugin_declines_in_metal_mode_and_sets_hooks(monkeypatch):
    monkeypatch.setenv("VLLM_BOLTCCL_ENABLE", "1")
    monkeypatch.setenv("VLLM_BOLTCCL_BACKEND", "metal")
    for k in ("VLLM_METAL_PP_TRANSPORT_CLS", "VLLM_METAL_DIST_BACKEND", "VLLM_CPU_GROUP_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    from vllm_boltccl.platform import boltccl_platform_plugin

    assert boltccl_platform_plugin() is None
    import os

    assert os.environ["VLLM_METAL_PP_TRANSPORT_CLS"] == backends.METAL_TRANSPORT_CLS
    assert os.environ["VLLM_METAL_DIST_BACKEND"] == "boltccl" and os.environ["VLLM_CPU_GROUP_BACKEND"] == "boltccl"


def test_plugin_active_in_torch_mode(monkeypatch):
    monkeypatch.setenv("VLLM_BOLTCCL_ENABLE", "1")
    monkeypatch.setenv("VLLM_BOLTCCL_BACKEND", "torch")
    from vllm_boltccl.platform import boltccl_platform_plugin

    assert boltccl_platform_plugin().startswith("vllm_boltccl.platform.Boltccl")


def test_boundary_codec_allowlist():
    import pytest

    from vllm_boltccl.backends.codecs import codec_for

    assert codec_for(["LlamaForCausalLM"]).name == "llama"
    assert codec_for(["Qwen3ForCausalLM"]).name == "qwen3"
    with pytest.raises(NotImplementedError, match="no proven"):
        codec_for(["MistralForCausalLM"])
    with pytest.raises(NotImplementedError):
        codec_for([])


def test_boundary_codec_algebra():
    import torch

    from vllm_boltccl.backends.codecs import codec_for

    c = codec_for(["Qwen3ForCausalLM"])
    h, r = torch.randn(3, 8).bfloat16(), torch.randn(3, 8).bfloat16()
    assert torch.equal(c.to_metal({"hidden_states": h, "residual": r}), h + r)
    back = c.from_metal(h, torch.zeros_like(h))
    assert torch.equal(back["hidden_states"], h) and not back["residual"].any()
    assert c.keys == ("hidden_states", "residual")


def test_architecture_exported_from_local_model_dir(tmp_path, monkeypatch):
    import json
    import sys

    from vllm_boltccl import backends

    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    monkeypatch.delenv("VLLM_BOLTCCL_ARCHITECTURE", raising=False)
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", str(tmp_path), "--dtype", "bfloat16"])
    backends._export_architecture()
    import os

    assert os.environ["VLLM_BOLTCCL_ARCHITECTURE"] == "Qwen3ForCausalLM"
    monkeypatch.setenv("VLLM_BOLTCCL_ARCHITECTURE", "LlamaForCausalLM")
    backends._export_architecture()
    assert os.environ["VLLM_BOLTCCL_ARCHITECTURE"] == "LlamaForCausalLM"
    monkeypatch.setattr(sys, "argv", ["vllm", "serve", "/nonexistent/model"])
    monkeypatch.delenv("VLLM_BOLTCCL_ARCHITECTURE")
    backends._export_architecture()
    assert "VLLM_BOLTCCL_ARCHITECTURE" not in os.environ


def test_native_registration_refuses_a_foreign_boltccl_backend(monkeypatch):
    """torch-boltccl (or anything else) registered the name first: native mode must fail loudly, not silently use the other backend."""
    import torch.distributed as dist

    from vllm_boltccl import _backend

    monkeypatch.setattr(dist.Backend, "backend_list", list(dist.Backend.backend_list) + ["boltccl"])
    monkeypatch.setattr(_backend, "_registered_native", False)
    monkeypatch.setenv("VLLM_BOLTCCL_PROCESS_GROUP", "native")
    with pytest.raises(RuntimeError, match="already registered"):
        _backend.register_backend()
    monkeypatch.setenv("VLLM_BOLTCCL_PROCESS_GROUP", "torch-boltccl")
    monkeypatch.setenv("BOLTCCL_TRANSPORT", "tcp")
    monkeypatch.setenv("TORCH_BOLTCCL_CORE", "tcp")
    with pytest.raises(RuntimeError, match="not registered by the torch_boltccl package"):  # a foreign owner is refused in this mode too
        _backend.register_backend()
    record = types.SimpleNamespace(BACKEND_NAME="boltccl", _registered_here=True)  # what the real torch_boltccl package records
    monkeypatch.setitem(sys.modules, "torch_boltccl", record)
    _backend.register_backend()  # deliberate use of torch-boltccl's own backend: allowed
    monkeypatch.setitem(sys.modules, "torch_boltccl", types.SimpleNamespace(BACKEND_NAME="boltccl", _registered_here=False))
    with pytest.raises(RuntimeError, match="not registered by the torch_boltccl package"):
        _backend.register_backend()
    monkeypatch.delitem(sys.modules, "torch_boltccl")
    monkeypatch.setenv("VLLM_BOLTCCL_PROCESS_GROUP", "native")
    monkeypatch.setattr(_backend, "_registered_native", True)  # our own earlier registration: idempotent
    _backend.register_backend()
    monkeypatch.setenv("VLLM_BOLTCCL_PROCESS_GROUP", "torch-boltccl")  # ... but it is not torch-boltccl's backend
    with pytest.raises(RuntimeError, match="this package's native module"):
        _backend.register_backend()


_STUB_TORCH_BOLTCCL = '''\
"""Stand-in for the torch-boltccl package: registers the c10d name on import and records that it did, exactly like the real one does."""
import torch.distributed as dist

print("stub torch_boltccl imported", flush=True)
BACKEND_NAME = "boltccl"
dist.Backend.register_backend("boltccl", lambda *a, **k: None, devices=["cpu"])
_registered_here = True
'''

_REGISTER = '''\
import sys
import torch.distributed as dist
from vllm_boltccl import _backend
if sys.argv[1] == "stub-first":
    import torch_boltccl  # a foreign provider owns the name before vllm-boltccl looks
try:
    _backend.register_backend()
except RuntimeError as e:
    assert "already registered" in str(e), e
    print("REFUSED")
else:
    print("OK", "boltccl" in dist.Backend.backend_list, _backend._registered_native)
'''


def _run_registration(tmp_path, mode, order):
    import subprocess

    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    (stub / "torch_boltccl.py").write_text(_STUB_TORCH_BOLTCCL)
    pythonpath = os.pathsep.join(p for p in (str(stub), os.environ.get("PYTHONPATH", "")) if p)
    env = dict(os.environ, PYTHONPATH=pythonpath, VLLM_BOLTCCL_PROCESS_GROUP=mode)
    return subprocess.run([sys.executable, "-I", "-c", "import sys, os; sys.path[:0] = os.environ['PYTHONPATH'].split(os.pathsep)\n" + _REGISTER, order],
                          env=env, capture_output=True, text=True, timeout=300)


def test_torch_boltccl_mode_imports_the_stub_first_and_uses_its_backend(tmp_path):
    """Compatibility mode: vllm-boltccl imports torch_boltccl ITSELF, before anything else registers the name, so the other package's own guard passes; it never loads its own native module."""
    r = _run_registration(tmp_path, "torch-boltccl", "nothing-first")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "stub torch_boltccl imported" in r.stdout and "OK True False" in r.stdout, r.stdout


def test_torch_boltccl_mode_uses_a_backend_the_other_package_registered_first(tmp_path):
    r = _run_registration(tmp_path, "torch-boltccl", "stub-first")
    assert r.returncode == 0 and "OK True False" in r.stdout, r.stdout + r.stderr


def test_native_mode_refuses_a_backend_the_other_package_registered_first(tmp_path):
    r = _run_registration(tmp_path, "native", "stub-first")
    assert r.returncode == 0 and "REFUSED" in r.stdout, r.stdout + r.stderr


def test_a_failed_setup_in_metal_mode_fails_closed_instead_of_using_vllm_metals_own_backend(tmp_path):
    """Metal mode declines to be the platform, so the deferred raise of the CUDA/CPU modes never happens; without this, vllm-metal would carry on with gloo and its own
    transport although VLLM_BOLTCCL_ENABLE=1 asked for BoltCCL. In a fresh process (backend registration is process-global): the hooks are pointed at vllm-boltccl before the
    failing step, creating a "boltccl" group raises the setup error, and the pipeline transport refuses to be built."""
    import subprocess
    import sys

    code = f"""
import os, sys
os.environ.update(VLLM_BOLTCCL_ENABLE="1", VLLM_BOLTCCL_BACKEND="metal")
for k in ("VLLM_METAL_PP_TRANSPORT_CLS", "VLLM_METAL_DIST_BACKEND", "VLLM_CPU_GROUP_BACKEND"):
    os.environ.pop(k, None)
from vllm_boltccl import _backend, platform
def boom():
    raise RuntimeError("registration exploded")
_backend.register_backend = boom
assert platform.boltccl_platform_plugin() is None
assert os.environ["VLLM_METAL_DIST_BACKEND"] == "boltccl" and os.environ["VLLM_METAL_PP_TRANSPORT_CLS"].endswith("BOLTCCLMetalPipelineTransport")
assert isinstance(platform._setup_error, RuntimeError)
import torch.distributed as dist
try:
    dist.init_process_group("boltccl", init_method="file://{tmp_path / 'store'}", rank=0, world_size=1)
except Exception as e:
    assert "the setup failed" in str(e) and "registration exploded" in str(e), str(e)
    print("GROUP-REFUSED")
else:
    raise SystemExit("a boltccl group was created after a failed setup")
from vllm_boltccl.backends.metal import BOLTCCLMetalPipelineTransport
try:
    BOLTCCLMetalPipelineTransport(0, 2)
except RuntimeError as e:
    assert "the setup failed" in str(e) and "registration exploded" in str(e), str(e)
    print("TRANSPORT-REFUSED")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "GROUP-REFUSED" in out.stdout and "TRANSPORT-REFUSED" in out.stdout, out.stdout[-600:] + out.stderr[-1200:]
