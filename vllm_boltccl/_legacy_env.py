"""Refusal of the environment variables of the names used before 0.9.0 (TBCCL_*, VLLM_TBCCL_*).

The variables were renamed and no alias is read. A variable that is silently ignored can change behaviour: an old TBCCL_TRANSPORT=tcp would no longer
restrict the transport, so a host with RDMA activated could select native. Importing the package with one still set therefore fails, naming the new name.
"""
import os
import sys

_PREFIXES = (("TBCCL_", "BOLTCCL_"), ("TORCH_TBCCL_", "TORCH_BOLTCCL_"), ("VLLM_TBCCL_", "VLLM_BOLTCCL_"), ("EXO_TBCCL_", "EXO_BOLTCCL_"))


def legacy_variables(environ=None):
    """Return {old name: new name} for every variable set under an old prefix."""
    env = os.environ if environ is None else environ
    found = {}
    for name in sorted(env):
        for old, new in _PREFIXES:
            if name.startswith(old):
                found[name] = new + name[len(old):]
                break
    return found


def reject_legacy_environment(environ=None):
    found = legacy_variables(environ)
    if not found:
        return
    listing = "; ".join(f"{old} -> {new}" for old, new in found.items())
    message = (
        "the environment sets variables of the names used before BoltCCL 0.9.0, which are no longer read (there are no aliases): "
        f"{listing}. Unset each one, or set the new name with the same value. An old TBCCL_TRANSPORT=tcp is not honoured any more: without "
        "BOLTCCL_TRANSPORT=tcp a host with RDMA activated can select native RDMA."
    )
    print(f"vllm-boltccl: {message}", file=sys.stderr)  # an import error can be swallowed by a plugin loader; say it once on stderr as well
    raise ImportError(f"vllm-boltccl: {message}")
