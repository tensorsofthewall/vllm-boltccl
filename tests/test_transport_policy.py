"""vllm-boltccl is TCP-only in this release: an explicit native request is a clear error (NotImplementedError), never a silent TCP group."""
import os
import types

import pytest
import torch.distributed as dist

from vllm_boltccl import _backend


@pytest.mark.parametrize("value", ["native", "NATIVE", " native "])
def test_an_explicit_native_request_is_refused_with_the_way_out(value):
    with pytest.raises(NotImplementedError) as e:
        _backend.refuse_native_transport({"BOLTCCL_TRANSPORT": value})
    text = str(e.value)
    assert "TCP-only in this release" in text and "torch-boltccl" in text and "exo-boltccl" in text
    assert "unset BOLTCCL_TRANSPORT or set BOLTCCL_TRANSPORT=tcp" in text and "never falls back" in text
    assert "unsupported" not in text  # not the bare core error this replaces


@pytest.mark.parametrize("env", [{}, {"BOLTCCL_TRANSPORT": ""}, {"BOLTCCL_TRANSPORT": "tcp"}, {"BOLTCCL_TRANSPORT": "auto"}])
def test_tcp_auto_and_unset_are_not_refused(env):
    _backend.refuse_native_transport(env)


def test_the_native_request_is_refused_before_any_native_call(monkeypatch):
    """The error comes from the Python wrapper of the c10d factory: the extension is not asked to bootstrap a communicator."""
    calls = []
    fake = types.SimpleNamespace(compiled_features=lambda: {"cpu": True}, create_backend=lambda *a: calls.append(a))
    captured = {}
    monkeypatch.setattr(dist.Backend, "backend_list", [b for b in dist.Backend.backend_list if b != "boltccl"])
    monkeypatch.setattr(dist.Backend, "register_backend", staticmethod(lambda name, fn, devices=None, **k: captured.update(fn=fn)))
    monkeypatch.setattr(_backend, "_load_native", lambda: fake)
    monkeypatch.setattr(_backend, "_registered_native", False)
    from vllm_boltccl import lifecycle

    monkeypatch.setattr(lifecycle, "install", lambda: None)
    monkeypatch.setenv("VLLM_BOLTCCL_PROCESS_GROUP", "native")
    _backend.register_backend()
    monkeypatch.setenv("BOLTCCL_TRANSPORT", "native")
    with pytest.raises(NotImplementedError, match="TCP-only"):
        captured["fn"](object(), 0, 2, None)
    assert calls == []
    monkeypatch.setenv("BOLTCCL_TRANSPORT", "tcp")
    monkeypatch.setattr(lifecycle, "note", lambda *a, **k: None)
    captured["fn"](object(), 0, 2, None)
    assert len(calls) == 1


def test_torch_boltccl_mode_selects_tcp_explicitly_and_refuses_native():
    """A torch-boltccl wheel can carry a native-capable core, where unset or auto would let it pick native RDMA: this release pins TCP."""
    for start in ({}, {"BOLTCCL_TRANSPORT": ""}, {"BOLTCCL_TRANSPORT": "auto"}, {"BOLTCCL_TRANSPORT": "tcp"}):
        env = dict(start)
        _backend._tcp_only_for_torch_boltccl(env)
        assert env["BOLTCCL_TRANSPORT"] == "tcp" and env["TORCH_BOLTCCL_CORE"] == "tcp"
    for bad in ({"BOLTCCL_TRANSPORT": "native"}, {"TORCH_BOLTCCL_CORE": "native"}):
        with pytest.raises(NotImplementedError, match="TCP-only"):
            _backend._tcp_only_for_torch_boltccl(dict(bad))
    env = {"TORCH_BOLTCCL_CORE": "tcp"}
    _backend._tcp_only_for_torch_boltccl(env)
    assert env["TORCH_BOLTCCL_CORE"] == "tcp"
