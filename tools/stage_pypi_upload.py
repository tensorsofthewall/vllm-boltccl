#!/usr/bin/env python3
"""Select the files that may be uploaded to PyPI from the assets of ONE GitHub release, without rebuilding anything.

    python tools/stage_pypi_upload.py --assets DIR --tag vX.Y.Z --out DIST [--manifest compatibility.json]

DIR holds the downloaded release assets (wheels, sdist, SHA256SUMS, SBOMs). Exit 1 with a reason on any of:
  - SHA256SUMS missing, or a wheel not listed in it, or a digest that differs (the files must be exactly the ones the release workflow built and summed);
  - a wheel whose name is not one of the manifest's ``release_assets`` for this version (no extra, none missing), or that is tagged with a bare ``linux_*`` platform
    (PyPI rejects it and it is not a portable wheel), or whose version differs from the tag;
  - a tag that is not ``v<project version>``.
Wheels for a torch series other than the primary one carry a local version segment (``vllm_boltccl-X.Y.Z+torch2.13-...``): PyPI does not accept local versions, and GitHub
normalizes the ``+`` in asset names, so they are attached to the release only inside neutrally named ZIP archives (``secondary_wheel_archives`` in the manifest). A loose
local-version wheel among the assets is refused, a ZIP archive is never staged (an archive the manifest does not list is refused), and no local version reaches the output.
"""
import argparse
import hashlib
import json
import re
import os
import shutil
import sys
from pathlib import Path


def fail(msg):
    sys.exit(f"stage_pypi_upload: REFUSED: {msg}")


def stage(assets: Path, tag: str, out: Path, manifest_path: Path) -> list:
    manifest = json.loads(manifest_path.read_text())
    m = re.fullmatch(r"v(\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?)", tag)
    if not m:
        fail(f"{tag!r} is not a release tag of the form vX.Y.Z")
    version = m.group(1)
    if version != manifest["package"]["target_release"]:
        fail(f"tag {tag} does not match the manifest's target release {manifest['package']['target_release']}")
    expected = sorted(a.format(version=version) for a in manifest["release_assets"] if a.endswith(".whl"))
    if not expected:
        fail("the manifest lists no wheels")
    all_wheels = sorted(p.name for p in assets.glob("*.whl"))
    local = [w for w in all_wheels if re.match(r"[^-]+-[^-]+\+", w)]  # name-version+local-...: built for another torch series, GitHub release only
    archives = sorted(a["name"].format(version=version) for a in manifest.get("secondary_wheel_archives", []))
    if any("+" in a for a in expected) or any(not a.endswith(".zip") or "+" in a for a in archives):
        fail("the manifest lists a local-version wheel among the PyPI release_assets, or an archive name with a '+' or without .zip")
    if local:
        fail(f"loose local-version wheels are not allowed among the release assets (they belong inside the ZIP archives): {local}")
    zips = sorted(p.name for p in assets.glob("*.zip"))
    if sorted(set(zips) - set(archives)):
        fail(f"ZIP archives that the manifest does not list in secondary_wheel_archives: {sorted(set(zips) - set(archives))}")
    wheels = all_wheels  # the ZIP archives are GitHub-release assets only: never staged, never uploaded
    bare = [w for w in wheels if re.search(r"-linux_[^.]*\.whl$", w)]
    if bare:
        fail(f"wheels with a bare linux_* platform tag are not uploadable: {bare}")
    if wheels != expected:
        fail(f"the release wheels differ from the manifest's release_assets: missing {sorted(set(expected) - set(wheels))}, unexpected {sorted(set(wheels) - set(expected))}")
    sums_file = assets / "SHA256SUMS"
    if not sums_file.is_file():
        fail("SHA256SUMS is not among the release assets")
    sums = {}
    for line in sums_file.read_text().splitlines():
        digest, _, name = line.strip().partition("  ")
        if digest:
            sums[name.lstrip("*")] = digest
    for w in wheels + zips:
        if w not in sums:
            fail(f"{w} is not listed in SHA256SUMS")
        actual = hashlib.sha256((assets / w).read_bytes()).hexdigest()
        if actual != sums[w]:
            fail(f"{w}: SHA-256 {actual} differs from SHA256SUMS {sums[w]}")
    out.mkdir(parents=True, exist_ok=True)
    for w in wheels:
        shutil.copy2(assets / w, out / w)
    assert all(w.endswith(".whl") and "+" not in w for w in os.listdir(out))  # neither a local version nor an archive reaches the upload directory
    return wheels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", required=True, type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parent.parent / "compatibility.json")
    a = ap.parse_args()
    for w in stage(a.assets, a.tag, a.out, a.manifest):
        print(f"staged {w}")
    print(f"{len(list(a.out.glob('*.whl')))} wheels staged (ZIP archives of other-series wheels are GitHub-release artifacts and are not uploaded); the source distribution (if any) is not uploaded to PyPI by design")


if __name__ == "__main__":
    main()
