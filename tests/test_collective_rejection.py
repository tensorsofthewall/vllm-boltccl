"""A collective refused by one rank on its own arguments aborts the group on every rank (libboltccl's contract for a rejected collective, kept by this adapter
for refusals it makes itself), for two, three and four ranks, whichever rank refuses. No vLLM is needed: the c10d backend is exercised directly."""
import os
import socket
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm_boltccl._C")
HERE = os.path.dirname(os.path.abspath(__file__))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(script, world, extra, timeout=120):
    master = _free_port()
    procs = []
    for rank in range(world):
        env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(master), RANK=str(rank), WORLD_SIZE=str(world),
                   BOLTCCL_LOCAL_ENDPOINT="127.0.0.1:0", OMP_NUM_THREADS="2", **extra)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        procs.append(subprocess.Popen([sys.executable, os.path.join(HERE, script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
    for rank, p in enumerate(procs):
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            out, _ = p.communicate()
            pytest.fail(f"rank {rank} hung:\n{out}")
        assert p.returncode == 0, f"rank {rank}: {out}"


@pytest.mark.parametrize("op", ["allreduce", "broadcast", "allgather"])
@pytest.mark.parametrize("world,refuser", [(2, 0), (2, 1), (3, 0), (3, 1), (4, 2)])
def test_rank_local_refusal_fails_every_rank(op, world, refuser):
    _run("_worker_reject.py", world, {"OP": op, "REFUSER": str(refuser)})


@pytest.mark.parametrize("refuser", [0, 1])
def test_gather_refusal_fails_both_ranks(refuser):
    """gather is two ranks only (other sizes are refused by every rank alike, which aborts nothing). A refusal on either rank fails the other."""
    _run("_worker_reject.py", 2, {"OP": "gather", "REFUSER": str(refuser)})


@pytest.mark.parametrize("op", ["allreduce", "broadcast", "allgather"])
@pytest.mark.parametrize("world", [2, 3, 4])
def test_all_ranks_zero_elements_is_valid(op, world):
    _run("_worker_zero.py", world, {"OP": op, "MODE": "all"})


@pytest.mark.parametrize("op", ["allreduce", "broadcast", "allgather"])
@pytest.mark.parametrize("world,empty", [(3, 0), (3, 2), (4, 1)])
def test_zero_elements_on_one_rank_fails_every_rank(op, world, empty):
    """From three ranks up libboltccl judges the descriptors, so a rank that passes zero elements while its peers pass some fails every rank. With two ranks
    libboltccl carries no descriptor and cannot see any count disagreement (docs/concepts/collectives.md): a core limit, not exercised here."""
    _run("_worker_zero.py", world, {"OP": op, "MODE": "one", "EMPTY": str(empty)})
