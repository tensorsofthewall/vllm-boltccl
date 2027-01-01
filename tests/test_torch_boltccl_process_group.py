"""Ownership of the c10d name "boltccl" against the REAL torch-boltccl package, in both import orders and both modes, each in a fresh process.

The compatibility mode (VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl) must only ever use a backend that torch_boltccl itself registered; a different provider that
owns the name is refused, and so is the native mode when another provider owns it. The real package needs a wheel or source build for the torch series and
CPython of this interpreter; set VLLM_BOLTCCL_TEST_TORCH_BOLTCCL to a directory that contains the ``torch_boltccl`` package to point at an overlay. Without it the tests skip.
"""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OVERLAY = os.environ.get("VLLM_BOLTCCL_TEST_TORCH_BOLTCCL", "")


def _env(mode, **extra):
    paths = [ROOT] + ([OVERLAY] if OVERLAY else []) + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env = {k: v for k, v in os.environ.items() if k not in ("BOLTCCL_TRANSPORT", "TORCH_BOLTCCL_CORE")}
    env.update(PYTHONPATH=os.pathsep.join(paths), VLLM_BOLTCCL_PROCESS_GROUP=mode, **extra)
    return env


def _run(code, mode, **extra):
    return subprocess.run([sys.executable, "-c", code], env=_env(mode, **extra), capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def real_torch_boltccl():
    probe = _run("import torch_boltccl; print('FILE', torch_boltccl.__file__, torch_boltccl.__version__, torch_boltccl._registered_here)", "torch-boltccl")
    if probe.returncode != 0:
        last = (probe.stderr.strip().splitlines() or ["no output"])[-1]
        pytest.skip(f"the real torch_boltccl package cannot be imported by {sys.executable} (needs a torch-boltccl build for this torch series and CPython; "
                    f"set VLLM_BOLTCCL_TEST_TORCH_BOLTCCL to an overlay directory): {last}")
    return probe.stdout.split()[1]


def test_torch_boltccl_imported_first_then_torch_boltccl_mode_uses_it(real_torch_boltccl):
    r = _run("import torch_boltccl\n"
             "from vllm_boltccl import _backend\n"
             "_backend.register_backend()\n"
             "import os\n"
             "print('OK', _backend._torch_boltccl_owns_backend(), _backend._registered_native, os.environ['BOLTCCL_TRANSPORT'], os.environ['TORCH_BOLTCCL_CORE'])",
             "torch-boltccl")
    assert r.returncode == 0 and "OK True False tcp tcp" in r.stdout, r.stdout + r.stderr


def test_vllm_boltccl_first_in_torch_boltccl_mode_imports_torch_boltccl_itself(real_torch_boltccl):
    r = _run("import sys\n"
             "from vllm_boltccl import _backend\n"
             "assert 'torch_boltccl' not in sys.modules\n"
             "_backend.register_backend()\n"
             "_backend.register_backend()  # idempotent\n"
             "print('OK', 'torch_boltccl' in sys.modules, _backend._torch_boltccl_owns_backend(), _backend._registered_native)",
             "torch-boltccl")
    assert r.returncode == 0 and "OK True True False" in r.stdout, r.stdout + r.stderr


def test_native_mode_after_torch_boltccl_was_imported_is_refused(real_torch_boltccl):
    r = _run("import torch_boltccl\n"
             "from vllm_boltccl import _backend\n"
             "try:\n"
             "    _backend.register_backend()\n"
             "except RuntimeError as e:\n"
             "    print('REFUSED', 'already registered' in str(e))\n"
             "else:\n"
             "    print('ACCEPTED')",
             "native")
    assert r.returncode == 0 and "REFUSED True" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("mode", ["torch-boltccl", "native"])
def test_a_foreign_provider_that_registered_the_name_first_is_refused(real_torch_boltccl, mode):
    r = _run("import sys, torch.distributed as dist\n"
             "dist.Backend.register_backend('boltccl', lambda *a, **k: None, devices=['cpu'])  # not torch_boltccl, not vllm_boltccl\n"
             "from vllm_boltccl import _backend\n"
             "try:\n"
             "    _backend.register_backend()\n"
             "except RuntimeError as e:\n"
             "    print('REFUSED', str(e)[:160])\n"
             "else:\n"
             "    print('ACCEPTED')\n"
             "print('torch_boltccl imported:', 'torch_boltccl' in sys.modules)",
             mode)
    assert r.returncode == 0 and "REFUSED" in r.stdout and "ACCEPTED" not in r.stdout, r.stdout + r.stderr
    assert "torch_boltccl imported: False" in r.stdout  # the refusal comes before importing anything that would be shadowed


def test_the_real_package_itself_refuses_a_foreign_owner_and_vllm_boltccl_still_refuses(real_torch_boltccl):
    r = _run("import torch.distributed as dist\n"
             "dist.Backend.register_backend('boltccl', lambda *a, **k: None, devices=['cpu'])\n"
             "try:\n"
             "    import torch_boltccl\n"
             "except RuntimeError as e:\n"
             "    print('PACKAGE-REFUSED')\n"
             "from vllm_boltccl import _backend\n"
             "try:\n"
             "    _backend.register_backend()\n"
             "except RuntimeError as e:\n"
             "    print('REFUSED', 'torch_boltccl package' in str(e))",
             "torch-boltccl")
    assert r.returncode == 0 and "PACKAGE-REFUSED" in r.stdout and "REFUSED True" in r.stdout, r.stdout + r.stderr


def test_an_explicit_native_request_is_refused_in_the_torch_boltccl_mode_before_anything_is_imported(real_torch_boltccl):
    r = _run("import sys\n"
             "from vllm_boltccl import _backend\n"
             "try:\n"
             "    _backend.register_backend()\n"
             "except NotImplementedError as e:\n"
             "    print('REFUSED', 'TCP-only' in str(e), 'torch_boltccl' in sys.modules)",
             "torch-boltccl", BOLTCCL_TRANSPORT="native")
    assert r.returncode == 0 and "REFUSED True False" in r.stdout, r.stdout + r.stderr
