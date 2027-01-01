# Migrating from vllm-tbccl

**vllm-tbccl was renamed vllm-boltccl**, and the rename is complete: the distribution, the Python import package, the c10d backend or exo communicator name and every environment variable now use the BoltCCL names, with no aliases. There is nothing to configure back: update the names once.

| Was | Is |
|---|---|
| distribution `vllm-tbccl` | `vllm-boltccl` |
| `import vllm_tbccl` | `import vllm_boltccl` |
| `TBCCL_*` and adapter variables (for example `VLLM_TBCCL_*`) | `BOLTCCL_*` and `VLLM_BOLTCCL_*` |

Uninstall the old distribution before installing the new one (`python -m pip uninstall vllm-tbccl`). Old environment variables are **refused**, not translated and not ignored: importing the package (and creating a BoltCCL communicator) fails with a message naming the `BOLTCCL_*` replacement, because a silently ignored `TBCCL_TRANSPORT=tcp` could let a host with RDMA activated select native. Unset the old variable or set the new one. The core's table of renamed identifiers is [Formerly TBCCL](https://boltccl.tensorsofthewall.com/en/latest/project/formerly-tbccl.html).
