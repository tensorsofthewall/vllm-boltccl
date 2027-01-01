"""vLLM-BoltCCL (formerly vllm-tbccl): carry vLLM device-group communication over BoltCCL.

Self-contained: a private c10d "tbccl" backend (vllm_tbccl._C) talks to a statically linked libtbccl through its C ABI. It does not use, import or
require torch-tbccl.
"""
from . import _migration

_migration.check()  # the renamed distribution must not be installed next to this one

__version__ = "0.4.0"
