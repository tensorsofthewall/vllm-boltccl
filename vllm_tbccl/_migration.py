"""Refuse to run next to the distribution this package was renamed from.

``vllm-tbccl`` (0.3.x and earlier) was renamed ``vllm-boltccl``. Both distributions install the same Python package, ``vllm_tbccl``, so an installed old
distribution and this one own the same files: pip does not detect that, and uninstalling the old distribution later would delete files of this one. The
import therefore stops with the two commands that repair the environment.
"""
from importlib import metadata

OLD_DISTRIBUTION = "vllm-tbccl"
NEW_DISTRIBUTION = "vllm-boltccl"


def check() -> None:
    try:
        old = metadata.version(OLD_DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return
    raise ImportError(
        f"the distribution {OLD_DISTRIBUTION} {old} is installed next to {NEW_DISTRIBUTION}; both install the package vllm_tbccl, so they conflict. "
        f"{OLD_DISTRIBUTION} was renamed {NEW_DISTRIBUTION}. Repair the environment with: "
        f"python -m pip uninstall {OLD_DISTRIBUTION} {NEW_DISTRIBUTION} && python -m pip install <the {NEW_DISTRIBUTION} wheel> "
        "(see docs/getting-started/migration.md)"
    )
