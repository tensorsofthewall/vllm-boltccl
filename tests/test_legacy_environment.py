"""Old (pre-0.9.0) environment variable names are refused, never silently ignored.

An old TBCCL_TRANSPORT=tcp must not leave the transport unrestricted: importing vllm_boltccl with it set fails and names BOLTCCL_TRANSPORT.
"""
import os
import subprocess
import sys

import pytest

CODE = "import vllm_boltccl"


def _import_with(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TBCCL_", "TORCH_TBCCL_", "VLLM_TBCCL_", "EXO_TBCCL_"))}
    env.update(extra)
    return subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("name", ["TBCCL_TRANSPORT", "TBCCL_VERBS_DEVICE", "TORCH_TBCCL_TRACE", "VLLM_TBCCL_ENABLE", "EXO_TBCCL_TRACE"])
def test_an_old_variable_is_refused_with_its_replacement(name):
    result = _import_with({name: "tcp"})
    assert result.returncode != 0, result.stdout
    new = name.replace("TBCCL", "BOLTCCL", 1) if name.startswith("TBCCL_") else name.replace("TBCCL", "BOLTCCL")
    assert f"{name} -> {new}" in result.stderr, result.stderr


def test_an_old_explicit_tcp_restriction_is_not_honoured_silently():
    result = _import_with({"TBCCL_TRANSPORT": "tcp"})
    assert result.returncode != 0
    assert "BOLTCCL_TRANSPORT=tcp" in result.stderr and "no aliases" in result.stderr, result.stderr


def test_the_module_reports_every_old_variable_and_nothing_else():
    from vllm_boltccl import _legacy_env

    env = {"TBCCL_TRANSPORT": "tcp", "EXO_TBCCL_TRACE": "1", "BOLTCCL_TRANSPORT": "tcp", "PATH": "/usr/bin", "MY_TBCCL_X": "1"}
    assert _legacy_env.legacy_variables(env) == {"EXO_TBCCL_TRACE": "EXO_BOLTCCL_TRACE", "TBCCL_TRANSPORT": "BOLTCCL_TRANSPORT"}
    with pytest.raises(ImportError):
        _legacy_env.reject_legacy_environment(env)
    _legacy_env.reject_legacy_environment({"BOLTCCL_TRANSPORT": "tcp"})
