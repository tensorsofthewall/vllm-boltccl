# Migrating from vllm-tbccl

**vllm-tbccl was renamed vllm-boltccl**, and the rename is complete: the distribution, the Python import package, the c10d backend or exo communicator name and every environment variable now use the BoltCCL names, with no aliases. There is nothing to configure back: update the names once.

| Was | Is |
|---|---|
| distribution `vllm-tbccl` | `vllm-boltccl` |
| `import vllm_tbccl` | `import vllm_boltccl` |
| `TBCCL_*` and adapter variables (for example `VLLM_TBCCL_*`) | `BOLTCCL_*` and `VLLM_BOLTCCL_*` |

Uninstall the old distribution before installing the new one (`python -m pip uninstall vllm-tbccl`). Old environment variables are **ignored**, not translated; in particular a leftover `TBCCL_TRANSPORT=tcp` no longer forces TCP. The core's table of renamed identifiers is [Formerly TBCCL](https://boltccl.tensorsofthewall.com/en/latest/project/formerly-tbccl.html).
