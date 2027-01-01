"""vLLM-BoltCCL (formerly vllm-boltccl): carry vLLM device-group communication over BoltCCL.

Self-contained: a private c10d "boltccl" backend (vllm_boltccl._C) talks to a statically linked libboltccl through its C ABI. It does not use, import or
require torch-boltccl.
"""
from . import _migration

_migration.check()  # the renamed distribution must not be installed next to this one

__version__ = "0.4.0"
