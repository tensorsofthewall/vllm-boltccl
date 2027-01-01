"""Helpers run as separate processes by tests/test_shutdown.py (no torch group, no sockets): a fake native module stands in for the groups."""
import multiprocessing as mp
import os
import sys
import time


def install_fake(marker, stall=0.0):
    from vllm_boltccl import lifecycle

    calls = []

    class Native:
        gone = False

        @staticmethod
        def live_groups():
            return [] if Native.gone else [(1, 0, 2)]

        @staticmethod
        def shutdown_group(gid):
            calls.append(gid)
            open(marker, "a").write("destroy\n")
            if stall:
                time.sleep(stall)
            Native.gone = True
            return (True, True, 0.0, "")

    lifecycle._native = lambda: Native
    return lifecycle, calls


def child(marker, report):
    os.environ["VLLM_BOLTCCL_EXIT_REPORT"] = report
    os.environ["VLLM_BOLTCCL_SHUTDOWN_HOOKS"] = "1"
    lifecycle, calls = install_fake(marker)
    lifecycle.install()   # starts the parent watch: this process is a multiprocessing child
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20 and not calls:
        time.sleep(0.05)
    sys.exit(0 if calls else 3)


if __name__ == "__main__":   # the parent: start the child, report its pid, die at once
    ctx = mp.get_context("fork")
    p = ctx.Process(target=child, args=(sys.argv[1], sys.argv[2]))
    p.start()
    print(p.pid, flush=True)
    os._exit(0)
