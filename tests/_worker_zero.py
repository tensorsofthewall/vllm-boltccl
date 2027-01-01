"""One rank of a collective in which zero elements are involved. MODE=all: every rank passes zero elements (the call is valid and the group stays usable).
MODE=one: only rank EMPTY does, its peers pass elements (a count disagreement). From three ranks up libboltccl judges the descriptors, so every rank must fail,
promptly, and nothing may pair with the call; with two ranks libboltccl carries no descriptor and cannot see the disagreement (documented limit, not run here).
OP=allreduce|broadcast|allgather."""
import os
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

from vllm_boltccl._backend import register_backend

register_backend()

op, mode, empty = os.environ["OP"], os.environ["MODE"], int(os.environ.get("EMPTY", "0"))
dist.init_process_group("boltccl", timeout=timedelta(seconds=60))
rank, world = dist.get_rank(), dist.get_world_size()
n = 0 if (mode == "all" or rank == empty) else 8
t = torch.ones(n)


def call():
    if op == "allreduce":
        return dist.all_reduce(t, async_op=True)
    if op == "broadcast":
        return dist.broadcast(t, src=0, async_op=True)
    return dist.all_gather([torch.zeros(n) for _ in range(world)], t, async_op=True)


t0 = time.monotonic()
if mode == "all":
    call().wait()
    x = torch.full((16,), float(rank + 1))
    dist.all_reduce(x)  # still a healthy group, and nothing was left on the wire
    assert torch.equal(x, torch.full((16,), float(world * (world + 1) // 2))), x
else:
    try:
        call().wait()
    except RuntimeError as e:
        assert "protocol_mismatch" in str(e) or "abort" in str(e) or "failed state" in str(e) or "peer" in str(e), e
    else:
        raise AssertionError("a collective with disagreeing counts completed")
    assert time.monotonic() - t0 < 20, "the failure was not prompt"
    for _ in range(2):
        t1 = time.monotonic()
        try:
            dist.all_reduce(torch.ones(8))
        except RuntimeError:
            pass
        else:
            raise AssertionError("a collective after a count disagreement completed")
        assert time.monotonic() - t1 < 10
dist.destroy_process_group()
print(f"rank {rank} ok")
sys.exit(0)
