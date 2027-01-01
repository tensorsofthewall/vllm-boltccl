"""vllm-boltccl shutdown (vllm_boltccl.lifecycle): graceful and interrupted stops are tested separately, on purpose. The interrupted cases are real signals and real
exits of real processes; none of them is made graceful, and the abrupt-peer-exit case keeps its error."""
import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")


def _names(doc):
    return [e["event"] for e in doc["events"]]


def _reports(prefix):
    import glob

    return {int(f.rsplit(".", 2)[-2]): json.load(open(f)) for f in glob.glob(prefix + ".*.json")}


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_probe(tmp_path, mode, *, sig=None, env=None, bound=20, wait_rank0_only=True, timeout=120):
    """Two ranks of examples/shutdown_probe.py. With ``sig`` the harness sends it to rank 0 once the probe says it is in the state under test."""
    pidfile, prefix = str(tmp_path / "pid"), str(tmp_path / "rep")
    init = f"tcp://127.0.0.1:{_free_port()}"
    procs = []
    for rank in (0, 1):
        e = dict(os.environ, VLLM_BOLTCCL_ENABLE="1", VLLM_BOLTCCL_PLATFORM="cpu", CUDA_VISIBLE_DEVICES="", BOLTCCL_LOCAL_ENDPOINT="127.0.0.1:0", RANK=str(rank),
                 PIDFILE=pidfile, VLLM_BOLTCCL_EXIT_REPORT=prefix)
        e.setdefault("VLLM_BOLTCCL_SHUTDOWN_HOOKS", "1")
        e.update(env or {})
        procs.append(subprocess.Popen([sys.executable, os.path.join(ROOT, "examples/shutdown_probe.py"), "--init", init, "--mode", mode, "--bound", str(bound)],
                                      env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    t0 = time.monotonic()
    if sig is not None:
        while not (os.path.exists(pidfile) and os.path.getsize(pidfile)) and time.monotonic() - t0 < 60:
            time.sleep(0.1)
        time.sleep(0.5)
        os.kill(int(open(pidfile).read()), sig)
    outs = []
    try:
        o0, _ = procs[0].communicate(timeout=timeout)
        outs.append((procs[0].returncode, o0))
    finally:
        procs[1].kill()
        o1, _ = procs[1].communicate()
        outs.append((procs[1].returncode, o1))
    return outs, _reports(prefix), procs[0].pid


# ---------------------------------------------------------------- unit level: a fake native module, no processes
@pytest.fixture
def life(tmp_path, monkeypatch):
    from vllm_boltccl import lifecycle

    lifecycle.reset_for_tests()
    monkeypatch.setenv("VLLM_BOLTCCL_EXIT_REPORT", str(tmp_path / "rep"))
    from _lifecycle_child import install_fake

    marker = str(tmp_path / "marker")
    lc, calls = install_fake(marker)
    yield lc, calls, marker
    lifecycle.reset_for_tests()


class TestGraceful:
    def test_shutdown_all_is_idempotent(self, life):
        lc, calls, _ = life
        assert lc.shutdown_all("explicit") == {"ok": True, "destroyed": 1, "failed": 0}
        assert lc.shutdown_all("explicit") == {"ok": True, "destroyed": 0}
        assert lc.shutdown_all("atexit") == {"ok": True, "destroyed": 0}
        assert calls == [1]   # destroyed exactly once, whatever the number of triggers

    def test_a_group_the_native_side_still_lists_is_not_destroyed_twice(self, life, monkeypatch):
        lc, calls, _ = life

        class Sticky:   # the native registry still lists the group on every call (a group torch keeps alive after its destroy)
            @staticmethod
            def live_groups():
                return [(7, 0, 2)]

            @staticmethod
            def shutdown_group(gid):
                calls.append(gid)
                return (True, True, 0.0, "")

        monkeypatch.setattr(lc, "_native", lambda: Sticky)
        for trigger in ("worker_shutdown", "signal:SIGTERM", "atexit"):
            lc.shutdown_all(trigger)
        assert calls == [7]

    def test_concurrent_triggers_destroy_once(self, life):
        lc, calls, _ = life
        threads = [threading.Thread(target=lc.shutdown_all, args=(f"t{i}",)) for i in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert calls == [1]

    def test_record_states_only_what_was_observed(self, life, tmp_path):
        lc, calls, _ = life
        lc.shutdown_all("explicit")
        doc = _reports(str(tmp_path / "rep"))[os.getpid()]
        assert _names(doc)[:4] == ["close_begin", "group_destroy_begin", "group_destroy_end", "close_end"]
        assert doc["goodbye"] == "not_observable_here" and doc["first_trigger"] == "explicit" and doc["first_signal"] is None
        assert doc["groups"][0]["ok"] is True and doc["groups"][0]["done"] is True

    def test_a_failing_group_is_recorded_and_does_not_stop_the_rest(self, tmp_path, monkeypatch):
        from vllm_boltccl import lifecycle

        lifecycle.reset_for_tests()
        monkeypatch.setenv("VLLM_BOLTCCL_EXIT_REPORT", str(tmp_path / "rep"))

        class N:
            ids = [(1, 0, 2), (2, 0, 2)]

            @staticmethod
            def live_groups():
                return list(N.ids)

            @staticmethod
            def shutdown_group(gid):
                if gid == 1:
                    raise RuntimeError("boom")
                return (True, True, 0.1, "")

        monkeypatch.setattr(lifecycle, "_native", lambda: N)
        r = lifecycle.shutdown_all("explicit")
        assert r == {"ok": False, "destroyed": 2, "failed": 1}
        g = _reports(str(tmp_path / "rep"))[os.getpid()]["groups"]
        assert [x["ok"] for x in g] == [False, True] and "boom" in g[0]["error"]
        lifecycle.reset_for_tests()

    @pytest.mark.parametrize("hooks", ["1", "0"])
    def test_two_processes_destroy_once_then_vllm_destroys(self, tmp_path, hooks):
        mode = "graceful" if hooks == "1" else "graceful_hooks_off"
        outs, reps, _ = run_probe(tmp_path, mode, env={"VLLM_BOLTCCL_SHUTDOWN_HOOKS": hooks})
        assert outs[0][0] == 0 and "rank 0 ok" in outs[0][1], outs[0][1][-2500:]
        doc = reps[[p for p in reps if reps[p]["events"] and "close_end" in _names(reps[p])][0]]
        n = _names(doc)
        assert n.count("group_destroy_begin") == n.count("group_destroy_end") >= 1 and n.count("close_end") == 1


class TestInterrupted:
    """None of these is graceful: a signal arrives, a process is killed, a parent dies, a peer exits abruptly."""

    def test_sigterm_while_idle_starts_the_destroy_before_vllm_handler_unwinds(self, tmp_path):
        outs, reps, pid = run_probe(tmp_path, "sigterm_idle", sig=signal.SIGTERM)
        assert outs[0][0] == 0 and "signal-started destroy" in outs[0][1], outs[0][1][-2500:]
        doc = reps[pid]
        assert doc["first_trigger"] == "signal:SIGTERM" and doc["first_signal"] == "SIGTERM" and "close_end" in _names(doc)

    def test_sigterm_while_blocked_in_a_receive_is_bounded_and_released_by_the_destroy(self, tmp_path):
        # the peer stays silent for 30 s: only the destroy can release the receive
        outs, reps, pid = run_probe(tmp_path, "sigterm_blocked", sig=signal.SIGTERM, bound=30)
        assert outs[0][0] == 0 and "rank 0 ok" in outs[0][1], outs[0][1][-2500:]
        n = _names(reps[pid])
        assert n.index("signal_seen_by_watcher") < n.index("close_begin") < n.index("close_end")

    def test_sigterm_without_the_hook_leaves_the_receive_blocked(self, tmp_path):
        """The mutant of 'remove the hook': with the automatic triggers off the same stop does not release the receive, and this test of the probe fails."""
        outs, reps, pid = run_probe(tmp_path, "sigterm_blocked", sig=signal.SIGTERM, bound=15, env={"VLLM_BOLTCCL_SHUTDOWN_HOOKS": "0"})
        assert outs[0][0] != 0, "the probe passed without the hook: it does not test the hook"

    def test_sigkill_during_the_destroy_leaves_a_record_that_does_not_claim_a_close(self, tmp_path):
        import threading as th

        pidfile = str(tmp_path / "pid")
        outs_box = {}

        def go():
            outs_box["r"] = run_probe(tmp_path, "sigkill_during", sig=signal.SIGKILL, bound=30)

        t = th.Thread(target=go)
        t.start()
        t.join(120)
        outs, reps, pid = outs_box["r"]
        assert outs[0][0] == -signal.SIGKILL
        doc = reps[pid]
        n = _names(doc)
        assert n[-1] == "group_destroy_begin" and "close_end" not in n and "group_destroy_end" not in n
        assert doc["groups"][-1]["done"] is False and doc["groups"][-1]["ok"] is None

    def test_sigkill_before_any_trigger_still_leaves_a_record_that_ends_at_group_created(self, tmp_path):
        outs, reps, pid = run_probe(tmp_path, "idle", sig=signal.SIGKILL, bound=30)
        assert outs[0][0] == -signal.SIGKILL
        n = _names(reps[pid])
        assert n and n[-1] == "group_created" and "close_begin" not in n and "close_end" not in n, n

    def test_the_parent_that_force_kills_a_tree_records_who_it_killed(self, tmp_path):
        prefix = str(tmp_path / "rep")
        out = subprocess.run([sys.executable, os.path.join(ROOT, "tests/_lifecycle_tree.py")], cwd=ROOT, capture_output=True, text=True, timeout=120,
                             env=dict(os.environ, PYTHONPATH=ROOT, VLLM_BOLTCCL_EXIT_REPORT=prefix, VLLM_BOLTCCL_ENABLE="1", VLLM_BOLTCCL_SHUTDOWN_HOOKS="1"))
        assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-1500:]
        child, grand, exitcode = (int(x) for x in out.stdout.split()[-3:])
        assert exitcode == -signal.SIGKILL
        doc = _reports(prefix)[int(out.stdout.split()[-4])]
        ev = [e for e in doc["events"] if e["event"] == "kill_process_tree"]
        assert len(ev) == 1 and ev[0]["root"] == child and ev[0]["signal"] == "SIGKILL" and grand in [d[0] for d in ev[0]["descendants"]], ev

    def test_the_executor_records_each_workers_exit_code_and_signal(self, tmp_path, monkeypatch):
        import multiprocessing as mp
        import types

        from vllm_boltccl import lifecycle

        lifecycle.reset_for_tests()
        monkeypatch.setenv("VLLM_BOLTCCL_EXIT_REPORT", str(tmp_path / "rep"))
        monkeypatch.setenv("VLLM_BOLTCCL_SHUTDOWN_HOOKS", "1")
        ctx = mp.get_context("fork")
        procs = [ctx.Process(target=time.sleep, args=(60,)), ctx.Process(target=lambda: os._exit(7))]
        [p.start() for p in procs]

        class WorkerProc:
            def shutdown(self):
                return "wp"

        class MultiprocExecutor:
            def shutdown(self):   # what vLLM's does, reduced: end the workers and wait
                procs[0].terminate()
                [p.join(10) for p in procs]

        mod = types.SimpleNamespace(WorkerProc=WorkerProc, MultiprocExecutor=MultiprocExecutor)
        lifecycle._patch_executor(mod)
        ex = MultiprocExecutor()
        ex.workers = [types.SimpleNamespace(rank=i, proc=p) for i, p in enumerate(procs)]
        mod.MultiprocExecutor.shutdown(ex)
        ev = {e["rank"]: e for e in _reports(str(tmp_path / "rep"))[os.getpid()]["events"] if e["event"] == "worker_exit"}
        assert (ev[0]["exitcode"], ev[0]["signal"]) == (-signal.SIGTERM, "SIGTERM") and (ev[1]["exitcode"], ev[1]["signal"]) == (7, None)
        assert mod.WorkerProc().shutdown() == "wp"
        lifecycle.reset_for_tests()

    def test_vllms_own_modules_are_patched_when_imported_after_install(self, tmp_path):
        code = ("from vllm_boltccl import lifecycle; lifecycle.install(); import vllm.v1.utils as u, vllm.v1.executor.multiproc_executor as m; "
                "print(getattr(u.kill_process_tree,'_vllm_boltccl_wrapped',False), getattr(m.WorkerProc.shutdown,'_vllm_boltccl_wrapped',False), getattr(m.MultiprocExecutor.shutdown,'_vllm_boltccl_wrapped',False))")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=180,
                             env=dict(os.environ, VLLM_BOLTCCL_EXIT_REPORT=str(tmp_path / "rep"), VLLM_BOLTCCL_SHUTDOWN_HOOKS="1", VLLM_BOLTCCL_ENABLE="1"))
        assert out.stdout.split()[-3:] == ["True", "True", "True"], out.stdout[-800:] + out.stderr[-800:]

    def test_parent_death_starts_the_destroy(self, tmp_path):
        marker, prefix = str(tmp_path / "marker"), str(tmp_path / "rep")
        out = subprocess.run([sys.executable, os.path.join(ROOT, "tests/_lifecycle_child.py"), marker, prefix], cwd=ROOT, capture_output=True, text=True,
                             env=dict(os.environ, PYTHONPATH=ROOT), timeout=60)
        child = int(out.stdout.split()[0])
        t0 = time.monotonic()
        while not os.path.exists(marker) and time.monotonic() - t0 < 30:
            time.sleep(0.1)
        assert open(marker).read() == "destroy\n"
        deadline = time.monotonic() + 10
        doc = None
        while time.monotonic() < deadline:
            r = _reports(prefix)
            if child in r and "close_end" in _names(r[child]):
                doc = r[child]
                break
            time.sleep(0.1)
        assert doc is not None and doc["first_trigger"] == "parent_exit"

    def test_abrupt_peer_exit_is_still_an_error_in_bounded_time(self, tmp_path):
        outs, reps, pid = run_probe(tmp_path, "peer_exit_recv", bound=30)
        assert outs[0][0] == 0 and "rank 0 ok error=" in outs[0][1], outs[0][1][-2500:]
        assert "peer_closed_cleanly" not in json.dumps(reps[pid])

    def test_a_second_caller_does_not_hang_behind_a_stuck_destroy(self, tmp_path, monkeypatch):
        from vllm_boltccl import lifecycle
        from _lifecycle_child import install_fake

        lifecycle.reset_for_tests()
        monkeypatch.setenv("VLLM_BOLTCCL_EXIT_REPORT", str(tmp_path / "rep"))
        lc, calls = install_fake(str(tmp_path / "marker"), stall=3.0)
        monkeypatch.setattr(lifecycle, "WAIT_S", 0.5)
        t = threading.Thread(target=lc.shutdown_all, args=("first",))
        t.start()
        time.sleep(0.3)
        t0 = time.monotonic()
        r = lc.shutdown_all("second")
        assert r["ok"] is False and time.monotonic() - t0 < 1.5
        t.join()
        assert "close_wait_timeout" in _names(_reports(str(tmp_path / "rep"))[os.getpid()])
        lifecycle.reset_for_tests()
