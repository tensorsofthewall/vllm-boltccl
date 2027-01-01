"""vLLM-BoltCCL (formerly vllm-tbccl): carry vLLM device-group communication over BoltCCL.

Self-contained: a private c10d "boltccl" backend (vllm_boltccl._C) talks to a statically linked libboltccl through its C ABI. It does not use, import or
require torch-boltccl.
"""
__version__ = "0.4.0"

from . import _legacy_env

_legacy_env.reject_legacy_environment()  # old variable names are refused, never ignored
