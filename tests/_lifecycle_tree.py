"""Run by tests/test_shutdown.py: a parent, a child that ignores SIGTERM and a grandchild, stopped through vLLM's real process-manager shutdown with no grace period."""
import multiprocessing as mp
import os
import signal
import time

from vllm_boltccl import lifecycle

lifecycle.install()
import vllm.v1.utils as u  # noqa: E402  (imported after install: the hook patches it)


def grandchild():
    time.sleep(60)


def child():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)   # the API-server role's SIGTERM is not enough: the tree is killed
    g = mp.get_context("fork").Process(target=grandchild)
    g.start()
    open(os.environ["VLLM_BOLTCCL_EXIT_REPORT"] + ".grand", "w").write(str(g.pid))
    time.sleep(60)


if __name__ == "__main__":
    c = mp.get_context("fork").Process(target=child)
    c.start()
    t0 = time.monotonic()
    while not os.path.exists(os.environ["VLLM_BOLTCCL_EXIT_REPORT"] + ".grand") and time.monotonic() - t0 < 20:
        time.sleep(0.05)
    time.sleep(0.3)
    u.shutdown([c], timeout=0)
    c.join(10)
    print(os.getpid(), c.pid, open(os.environ["VLLM_BOLTCCL_EXIT_REPORT"] + ".grand").read(), c.exitcode)
