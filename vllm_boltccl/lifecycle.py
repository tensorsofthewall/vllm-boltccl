"""Idempotent shutdown of every BoltCCL process group in this process, and an opt-in record of how the process stopped.

Why this exists. The communicator (and, over the native transport, the hub link and its Goodbye) is destroyed when the last ``ProcessGroupBOLTCCL`` is. In a vLLM
worker that happens at the very end of ``WorkerProc.shutdown`` (after the model worker's own, possibly slow, shutdown), so a worker that is told to stop can
be killed before it ever gets there. ``shutdown_all`` makes the destroy a step that can be taken first, from several triggers, any number of times:

Triggers, by what reaches which worker (all off unless ``VLLM_BOLTCCL_SHUTDOWN_HOOKS=1``):

* ``worker_proc_shutdown``: vLLM's ``WorkerProc.shutdown`` (patched when its module is imported, on every platform including the Metal worker, which has no subclass of
  ours); runs on both the death-pipe path and the SIGTERM path, ahead of the model worker's own, possibly slow, shutdown;
* ``worker_shutdown``: the CUDA / CPU worker subclasses (``worker.py``); ``transport_close``: the Metal pipeline transport's ``close()`` (vllm-metal does not call it today);
* ``signal:<NAME>``: a wrapper around ``signal.signal`` that sees vLLM's own SIGTERM / SIGINT handler being installed, starts the destroy on a helper thread (the interrupted
  main thread is never blocked) and runs vLLM's handler unchanged; a wakeup-descriptor reader does the same while the main thread is blocked in a BoltCCL wait;
* ``parent_exit``: the multiprocessing parent's death. In vLLM's API-server role this is too late to matter: the tree is killed children first and the parent after;
* ``atexit``: fallback.

What it cannot do: a process that is sent SIGKILL, or whose parent force-kills its whole tree, stops at once and runs nothing (vLLM's API-server role does
exactly that to the EngineCore tree when ``shutdown_timeout`` is 0, see the BCCL-7A close-path investigation). The record is how that shows: stages are
written as they happen, so a process that dies in the middle leaves a file whose last stage is not ``close_end``.

The record (``VLLM_BOLTCCL_EXIT_REPORT=<prefix>``, file ``<prefix>.<pid>.json``, rewritten atomically at every stage) states only what this process observed:
the triggers, signals, each group's destroy start / end / duration / error, and ``exit_reached`` at interpreter exit. It does not know its own exit status
(only the parent can), and it does not know whether the peer's Goodbye arrived: libboltccl's C ABI does not expose that, so ``goodbye`` is always
``"not_observable_here"``; the core's link report (``BOLTCCL_VERBS_LINK_REPORT``) carries it. ``close_end`` means every group's destroy returned, nothing more.

``VLLM_BOLTCCL_SHUTDOWN_HOOKS=1`` turns the automatic triggers on; the default (``0``) changes nothing about how a process stops (the registry, explicit ``shutdown_all`` calls and the record stay; this is also the default), so a hardware run can compare.
"""
import atexit
import json
import os
import signal
import threading
import time

REPORT_ENV = "VLLM_BOLTCCL_EXIT_REPORT"
HOOKS_ENV = "VLLM_BOLTCCL_SHUTDOWN_HOOKS"
# How long a second caller waits for a destroy that another thread has in progress. libboltccl bounds its own close (2 s plus 0.5 s of margin and 0.5 s to
# flush); this is only the wait of a caller that must not hang if that other thread is stuck. It is not a change of any teardown bound.
WAIT_S = 4.0

_lock = threading.Lock()          # held while groups are being destroyed
_state = threading.RLock()        # protects the registry and the record (re-entrant: a signal handler may run while the main thread holds it)
_groups: dict = {}                # native group id -> {"rank", "world_size", "done", "destroy_ms", "ok", "error"} (a group is claimed at most once)
_events: list = []
_meta = {"first_trigger": None, "first_signal": None}
_installed = False
_parent_watch = False


def hooks_enabled() -> bool:
    return os.environ.get("VLLM_BOLTCCL_SHUTDOWN_HOOKS", "0") not in ("", "0")


def _now() -> dict:
    return {"t_mono_ns": time.monotonic_ns(), "t_wall": time.time()}


def _report_path() -> str | None:
    prefix = os.environ.get("VLLM_BOLTCCL_EXIT_REPORT")
    return f"{os.path.abspath(prefix)}.{os.getpid()}.json" if prefix else None


def _write() -> None:
    path = _report_path()
    if not path:
        return
    with _state:
        doc = {"pid": os.getpid(), "hooks": hooks_enabled(), "goodbye": "not_observable_here", "first_trigger": _meta["first_trigger"],
               "first_signal": _meta["first_signal"], "groups": [dict(m, id=i) for i, m in _groups.items()], "events": list(_events)}
    tmp = f"{path}.tmp{threading.get_ident()}"
    try:
        with open(tmp, "w") as fh:
            json.dump(doc, fh)
        os.replace(tmp, path)
    except OSError:
        pass  # the record is evidence, never a reason to fail a shutdown


def note(event: str, **kw) -> None:
    with _state:
        _events.append({"event": event, **_now(), **kw})
    _write()


def _native():
    from ._backend import _load_native

    return _load_native()


def live_groups() -> int:
    """Number of groups that still own a communicator."""
    try:
        return len(_native().live_groups())
    except Exception:  # noqa: BLE001 - the native module is not usable here: nothing to destroy
        return 0


def shutdown_all(reason: str, *, signum: int | None = None) -> dict:
    """Destroy every group of this process that still owns a communicator, once each. Safe to call from any thread, any number of times, and while another call is
    in progress (it waits at most ``WAIT_S`` for that one). Returns a summary; never raises."""
    with _state:
        if _meta["first_trigger"] is None:
            _meta["first_trigger"] = reason
        if signum is not None and _meta["first_signal"] is None:
            _meta["first_signal"] = signal.Signals(signum).name
    if not _lock.acquire(timeout=WAIT_S):
        note("close_wait_timeout", trigger=reason, wait_s=WAIT_S)
        return {"ok": False, "reason": "another shutdown did not finish in time"}
    try:
        try:
            native = _native()
            todo = []
            with _state:
                for gid, rank, size in native.live_groups():
                    if gid not in _groups:   # claimed: a later or concurrent call never destroys it again
                        _groups[gid] = {"rank": rank, "world_size": size, "done": False, "destroy_ms": None, "ok": None, "error": None}
                        todo.append(gid)
        except Exception as e:  # noqa: BLE001
            note("close_unavailable", trigger=reason, error=f"{type(e).__name__}: {e}"[:200])
            return {"ok": False, "reason": "native module unavailable"}
        if not todo:
            note("close_noop", trigger=reason)
            return {"ok": True, "destroyed": 0}
        note("close_begin", trigger=reason, groups=len(todo))
        failed = 0
        for gid in todo:
            m = _groups[gid]
            note("group_destroy_begin", id=gid, rank=m["rank"], trigger=reason)
            t0 = time.monotonic()
            try:
                found, ok, ms, err = native.shutdown_group(gid)
                m["ok"], m["error"] = bool(ok or not found), (err or None)
            except BaseException as e:  # noqa: BLE001 - recorded; the remaining groups are still destroyed
                m["ok"], m["error"] = False, f"{type(e).__name__}: {e}"[:200]
            if not m["ok"]:
                failed += 1
            m["done"] = True
            m["destroy_ms"] = round((time.monotonic() - t0) * 1e3, 3)
            note("group_destroy_end", id=gid, rank=m["rank"], ok=m["ok"], destroy_ms=m["destroy_ms"], error=m["error"])
        note("close_end", trigger=reason, failed=failed)
        return {"ok": failed == 0, "destroyed": len(todo), "failed": failed}
    finally:
        _lock.release()


def _background(reason: str, signum: int | None = None) -> None:
    threading.Thread(target=shutdown_all, args=(reason,), kwargs={"signum": signum}, daemon=True, name="vllm-boltccl-shutdown").start()


def _watch_parent() -> None:
    """In a multiprocessing child (a vLLM worker), start the destroy the moment the parent is gone. vLLM's own death-pipe monitor reaches the same event."""
    global _parent_watch
    if _parent_watch or not hooks_enabled():
        return
    import multiprocessing as mp

    parent = mp.parent_process()
    if parent is None:
        return
    _parent_watch = True

    def wait():
        from multiprocessing.connection import wait as mp_wait

        mp_wait([parent.sentinel])
        note("parent_exit")
        shutdown_all("parent_exit")

    threading.Thread(target=wait, daemon=True, name="vllm-boltccl-parent-watch").start()


_wrapped_signals: set = set()
_wakeup_started = False


def _start_wakeup_watcher() -> None:
    """A Python signal handler runs only when the main thread is back in the interpreter, and a worker that is blocked in a BoltCCL wait is not. The C-level signal
    handler writes the signal number to the wakeup descriptor at once, so a thread reading it can start the destroy while the main thread is still blocked
    (the destroy fails the pending operation, which is what unblocks the main thread). Skipped, and recorded, when the descriptor is already in use or when
    this is not the main thread."""
    global _wakeup_started
    if _wakeup_started:
        return
    import socket

    r, w = socket.socketpair()
    w.setblocking(False)
    try:
        old = signal.set_wakeup_fd(w.fileno(), warn_on_full_buffer=False)
    except ValueError:
        r.close(); w.close()
        note("wakeup_fd_unavailable", why="not the main thread")
        return
    if old != -1:
        signal.set_wakeup_fd(old, warn_on_full_buffer=False)
        r.close(); w.close()
        note("wakeup_fd_unavailable", why="already in use")
        return
    _wakeup_started = True

    def watch():
        keep = (r, w)  # the pair lives as long as the thread
        while True:
            try:
                data = keep[0].recv(64)
            except OSError:
                return
            if not data:
                return
            for b in data:
                if b in _wrapped_signals and live_groups():
                    name = signal.Signals(b).name
                    note("signal_seen_by_watcher", signum=b, name=name)
                    shutdown_all(f"signal:{name}", signum=b)

    threading.Thread(target=watch, daemon=True, name="vllm-boltccl-signal-watch").start()


def _install_signal_hook() -> None:
    real = signal.signal
    if getattr(real, "_vllm_boltccl_wrapped", False):
        return

    def signal_signal(signum, handler):
        if signum in (signal.SIGTERM, signal.SIGINT) and callable(handler) and hooks_enabled():
            orig = handler
            _wrapped_signals.add(int(signum))
            if threading.current_thread() is threading.main_thread():
                _start_wakeup_watcher()

            def wrapped(sig, frame):
                if live_groups():
                    note("signal", signum=sig, name=signal.Signals(sig).name)
                    _background(f"signal:{signal.Signals(sig).name}", sig)
                return orig(sig, frame)

            wrapped._vllm_boltccl_wrapped = True
            handler = wrapped
        return real(signum, handler)

    signal_signal._vllm_boltccl_wrapped = True
    signal_signal.__wrapped__ = real
    signal.signal = signal_signal


# ---- what the surviving parent can see (only with VLLM_BOLTCCL_EXIT_REPORT or the hooks on): the processes it kills, and its workers' exit codes ----
_PATCHES: dict = {}


def _patch_utils(mod) -> None:
    orig = mod.kill_process_tree
    if getattr(orig, "_vllm_boltccl_wrapped", False):
        return

    def kill_process_tree(pid):
        try:
            import psutil

            kids = [[c.pid, c.name()] for c in psutil.Process(pid).children(recursive=True)]
        except Exception:  # noqa: BLE001 - evidence only
            kids = None
        note("kill_process_tree", root=pid, descendants=kids, signal="SIGKILL")
        return orig(pid)

    kill_process_tree._vllm_boltccl_wrapped = True
    mod.kill_process_tree = kill_process_tree


def _patch_executor(mod) -> None:
    if getattr(mod.WorkerProc.shutdown, "_vllm_boltccl_wrapped", False):
        return
    wp, ex = mod.WorkerProc.shutdown, mod.MultiprocExecutor.shutdown

    def worker_proc_shutdown(self, *a, **k):
        if hooks_enabled():
            shutdown_all("worker_proc_shutdown")
        return wp(self, *a, **k)

    def executor_shutdown(self, *a, **k):
        procs = [(getattr(w, "rank", None), w.proc) for w in (getattr(self, "workers", None) or []) if getattr(w, "proc", None) is not None]
        try:
            return ex(self, *a, **k)
        finally:
            for rank, p in procs:
                code = p.exitcode
                note("worker_exit", rank=rank, pid=p.pid, exitcode=code, signal=(signal.Signals(-code).name if isinstance(code, int) and code < 0 else None), alive=p.is_alive())

    worker_proc_shutdown._vllm_boltccl_wrapped = executor_shutdown._vllm_boltccl_wrapped = True
    mod.WorkerProc.shutdown, mod.MultiprocExecutor.shutdown = worker_proc_shutdown, executor_shutdown


_PATCHES.update({"vllm.v1.utils": _patch_utils, "vllm.v1.executor.multiproc_executor": _patch_executor})
_finder_installed = False


def _apply(name: str, mod) -> None:
    try:
        _PATCHES[name](mod)
    except Exception as e:  # noqa: BLE001 - a patch that does not fit this vLLM is recorded, never fatal
        note("patch_failed", module=name, error=f"{type(e).__name__}: {e}"[:200])


def _install_import_patches() -> None:
    """Apply the patches above when (or if already) their modules are imported, without importing vLLM from here."""
    global _finder_installed
    import importlib.abc
    import importlib.util
    import sys

    for name in _PATCHES:
        if name in sys.modules:
            _apply(name, sys.modules[name])
    if _finder_installed:
        return
    _finder_installed = True
    busy: set = set()

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _PATCHES or name in busy:
                return None
            busy.add(name)
            try:
                spec = importlib.util.find_spec(name)
            except Exception:  # noqa: BLE001
                return None
            finally:
                busy.discard(name)
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                return None
            orig_exec = spec.loader.exec_module

            def exec_module(module, _orig=orig_exec, _name=name):
                _orig(module)
                _apply(_name, module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, Finder())


def _at_exit() -> None:
    note("exit_reached")
    if hooks_enabled():
        shutdown_all("atexit")


def install() -> None:
    """Idempotent. Called when the backend is registered."""
    global _installed
    if _installed:
        return
    _installed = True
    if hooks_enabled():
        _install_signal_hook()
        _watch_parent()
    if hooks_enabled() or os.environ.get("VLLM_BOLTCCL_EXIT_REPORT"):
        _install_import_patches()
    atexit.register(_at_exit)


def reset_for_tests() -> None:
    with _state:
        _groups.clear()
        _events.clear()
        _meta.update(first_trigger=None, first_signal=None)
