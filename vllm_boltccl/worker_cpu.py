"""CPU worker for heterogeneous pipelines (see ``worker.py``): KV-cache layout agreement and the persistent PP receive buffer a CPU eager worker never creates."""
from . import _vllm_compat as compat
from .worker import _HeteroLayouts, get_pp_group

CPUWorker = compat.import_vllm_symbols("vllm.v1.worker.cpu_worker", "CPUWorker")


class BoltcclCpuWorker(_HeteroLayouts, CPUWorker):
    _boltccl_kind = "cpu"

    def load_model(self, *args, **kwargs):
        out = super().load_model(*args, **kwargs)
        runner = self.model_runner
        # A runner that owns a pipeline handler (vLLM 0.36 and later) allocates the receive buffer itself; only the runner that leaves it to the warm-up needs this.
        if (hasattr(runner, "intermediate_tensors") and runner.intermediate_tensors is None and getattr(runner, "pp_handler", None) is None
                and not get_pp_group().is_first_rank):
            runner.intermediate_tensors = runner.model.make_empty_intermediate_tensors(
                batch_size=runner.max_num_tokens, dtype=runner.model_config.dtype, device=runner.device)
        return out
