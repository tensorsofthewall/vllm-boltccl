"""Shutdown behaviour of the BoltCCL groups under vLLM's GroupCoordinator, graceful and interrupted cases kept apart (two local processes, no model).

Graceful (both ranks stop normally):
  --mode graceful          healthy exchange, shutdown_all() twice, then vLLM's own destroy: every group destroyed exactly once, record complete, a later operation fails fast
  --mode graceful_hooks_off  the same with VLLM_BOLTCCL_SHUTDOWN_HOOKS=0: the explicit call still works, no automatic trigger is installed
Interrupted:
  --mode sigterm_idle      rank 0 gets SIGTERM from rank 1 while idle in Python (vLLM's handler style: raises SystemExit): the destroy starts from the signal, the record names it
  --mode sigterm_blocked   rank 0 gets SIGTERM while its main thread is blocked in a receive from a silent peer
  --mode sigkill_during    rank 0 is killed with SIGKILL while a destroy is in progress (stalled on purpose): the record must not claim a clean close
  --mode idle              rank 0 does nothing after the exchange (the harness kills it with SIGKILL before any trigger fires)
  --mode peer_exit_recv    abrupt peer exit (os._exit) with a receive pending: an error in bounded time, and the record must not say the peer left cleanly
"""
import argparse
import json
import os
import signal
import sys
import time

import torch

from vllm_boltccl._backend import register_backend

register_backend()
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state as ps
from vllm.platforms import current_platform

from vllm_boltccl import lifecycle

p = argparse.ArgumentParser()
p.add_argument("--init", required=True)
p.add_argument("--rank", type=int, default=int(os.environ.get("RANK", "0")))
p.add_argument("--mode", required=True)
p.add_argument("--bound", type=float, default=30.0)
a = p.parse_args()
rank = a.rank
host, port = a.init[len("tcp://"):].rsplit(":", 1)


def vllm_style_handler(signum, frame):
    raise SystemExit(0)  # what vLLM's worker handler does


def init():
    ps.init_distributed_environment(world_size=2, rank=rank, distributed_init_method=f"tcp://{host}:{port}", local_rank=0, backend=current_platform.dist_backend)
    ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=2)
    return ps.get_pp_group()


def exchange(pp, n=64):
    x = {"hidden_states": torch.full((n, 128), float(rank + 1), dtype=torch.bfloat16).to(pp.device)}
    if rank == 0:
        pp.send_tensor_dict(x)
        pp.recv_tensor_dict()
    else:
        pp.recv_tensor_dict()
        pp.send_tensor_dict(x)


def record():
    path = lifecycle._report_path()
    return json.load(open(path)) if path and os.path.exists(path) else None


def names(doc):
    return [e["event"] for e in doc["events"]]


def graceful():
    pp = init()
    exchange(pp)
    first = lifecycle.shutdown_all("explicit")
    second = lifecycle.shutdown_all("explicit")
    doc = record()
    n = names(doc)
    groups = doc["groups"]
    assert first["ok"] and first["destroyed"] >= 1, first
    assert second == {"ok": True, "destroyed": 0}, second
    assert n.count("group_destroy_begin") == len(groups) == n.count("group_destroy_end"), n
    assert n.count("close_begin") == 1 and n.count("close_end") == 1 and n.count("close_noop") == 1, n
    assert all(g["done"] and g["ok"] for g in groups), groups
    assert doc["goodbye"] == "not_observable_here"
    t0 = time.monotonic()
    try:
        pp.send_tensor_dict({"hidden_states": torch.zeros(4, 4).to(pp.device)})
        raise AssertionError("an operation after the shutdown succeeded")
    except AssertionError:
        raise
    except Exception as e:  # noqa: BLE001
        assert "shut down" in str(e) or "failed" in str(e), e
    assert time.monotonic() - t0 < 5
    ps.destroy_model_parallel()   # vLLM's own destroy after ours: must neither hang nor raise
    ps.destroy_distributed_environment()
    assert lifecycle.shutdown_all("explicit") == {"ok": True, "destroyed": 0}
    print(f"rank {rank} ok groups={len(groups)}", flush=True)


def graceful_hooks_off():
    assert not lifecycle.hooks_enabled()
    assert not getattr(signal.signal, "_vllm_boltccl_wrapped", False)
    pp = init()
    exchange(pp)
    assert lifecycle.shutdown_all("explicit")["ok"]
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()
    print(f"rank {rank} ok hooks_off", flush=True)


def wait_record(pred, bound=20.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < bound:
        doc = record()
        if doc and pred(doc):
            return doc
        time.sleep(0.05)
    return record()


def ready():
    """Tell the harness this process is in the state under test (the signal is sent from outside, so it arrives like a real one)."""
    open(os.environ["PIDFILE"], "w").write(str(os.getpid()))


def sigterm_idle():
    signal.signal(signal.SIGTERM, vllm_style_handler)   # installed AFTER the plugin, like vLLM's worker_main
    pp = init()
    exchange(pp)
    if rank == 1:
        time.sleep(a.bound)
        return
    ready()
    try:
        time.sleep(a.bound)
    except SystemExit:
        doc = wait_record(lambda d: "close_end" in names(d))
        n = names(doc)
        assert "signal" in n and "close_end" in n, n
        assert doc["first_signal"] == "SIGTERM" and doc["first_trigger"] == "signal:SIGTERM", doc
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()
        print("rank 0 ok signal-started destroy", flush=True)
        return
    raise AssertionError("SIGTERM did not reach the handler")


def sigterm_blocked():
    signal.signal(signal.SIGTERM, vllm_style_handler)
    pp = init()
    exchange(pp)
    if rank == 1:
        time.sleep(a.bound)
        return
    ready()
    t0 = time.monotonic()
    outcome = None
    try:
        pp.recv_tensor_dict()
        outcome = "recv returned"
    except SystemExit:
        outcome = "systemexit"
    except Exception as e:  # noqa: BLE001
        outcome = f"error:{str(e)[:80]}"
    dt = time.monotonic() - t0
    doc = wait_record(lambda d: "close_end" in names(d), 10)
    print(f"rank 0 blocked-recv outcome={outcome} after {dt:.2f}s record={names(doc)}", flush=True)
    assert "signal_seen_by_watcher" in names(doc), "the signal was never seen while the main thread was blocked"
    assert "close_end" in names(doc)
    assert dt < 10, f"the blocked receive was not released by the destroy (took {dt:.1f}s)"
    print("rank 0 ok", flush=True)


def _stall():
    ready()
    time.sleep(60)


def sigkill_during():
    pp = init()
    exchange(pp)
    if rank == 1:
        time.sleep(a.bound)
        return
    # a group whose destroy does not return: the native call is replaced for this process by one that stalls (the process does not live to finish it)
    native = lifecycle._native()
    lifecycle._native = lambda: type("N", (), {"live_groups": staticmethod(native.live_groups), "shutdown_group": staticmethod(lambda gid: _stall())})
    lifecycle.shutdown_all("explicit")


def idle():
    pp = init()
    exchange(pp)
    if rank == 0:
        ready()
    time.sleep(a.bound)


def peer_exit_recv():
    pp = init()
    exchange(pp)
    if rank == 1:
        time.sleep(0.5)
        print("rank 1 exiting abruptly", flush=True)
        os._exit(0)
    t0 = time.monotonic()
    err = None
    try:
        pp.recv_tensor_dict()
    except Exception as e:  # noqa: BLE001
        err = e
    dt = time.monotonic() - t0
    assert err is not None and dt < a.bound, (err, dt)
    r = lifecycle.shutdown_all("explicit")
    doc = record()
    # the record states what this side did; it must not describe the peer's exit as orderly
    assert doc["goodbye"] == "not_observable_here" and "peer_closed_cleanly" not in json.dumps(doc)
    print(f"rank 0 ok error={type(err).__name__} after {dt:.2f}s close={r}", flush=True)
    sys.stdout.flush()
    os._exit(0)


with set_current_vllm_config(VllmConfig()):
    globals()[a.mode]()
