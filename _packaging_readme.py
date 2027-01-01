"""The README as the package long description: relative links and images become absolute URLs of the tagged source.

Used by setup.py at build time only (it is in the source distribution, not in the wheel). PyPI renders the README outside the repository, so ``branding/...svg`` and
``docs/...md`` would be broken there. The target is the immutable release tag ``v<version>`` (override: ``VLLM_BOLTCCL_README_REF``, for example a commit while testing);
the repository file itself is not changed.
"""
import posixpath
import re

REPO = "https://github.com/tensorsofthewall/vllm-boltccl"
RAW = "https://raw.githubusercontent.com/tensorsofthewall/vllm-boltccl"
IMAGE_SUFFIXES = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")
_TARGET = re.compile(r'(\]\(|\bsrcset="|\bsrc="|\bhref=")([^)"\s]+)')


def _absolute(target: str, ref: str) -> str:
    if re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", target) or target.startswith(("#", "/", "//")):
        return target  # already absolute (scheme, anchor, or site-rooted)
    path, sep, fragment = target.partition("#")
    path = posixpath.normpath(path)
    base = RAW if path.lower().endswith(IMAGE_SUFFIXES) else f"{REPO}/blob"
    return f"{base}/{ref}/{path}{sep}{fragment}"


def long_description(readme: str, version: str, ref: str = "") -> str:
    ref = ref or f"v{version}"
    return _TARGET.sub(lambda m: m.group(1) + _absolute(m.group(2), ref), readme)


def relative_targets(text: str) -> list:
    """Targets that would not resolve outside the repository (for the wheel inspector and tests)."""
    return [t for _, t in _TARGET.findall(text) if _absolute(t, "x") != t]
