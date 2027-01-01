"""CUDA worker for heterogeneous pipelines (see ``worker.py``): reports KV-cache layouts compatible with a CPU pipeline peer. Imports only the CUDA worker module (the CPU
worker module has import-time side effects that must not run in a CUDA process)."""
from . import _vllm_compat as compat
from .worker import _HeteroLayouts

Worker = compat.import_vllm_symbols("vllm.v1.worker.gpu_worker", "Worker")


class BoltcclGpuWorker(_HeteroLayouts, Worker):
    _boltccl_kind = "cuda"
