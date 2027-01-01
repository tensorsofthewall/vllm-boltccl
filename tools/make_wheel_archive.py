#!/usr/bin/env python3
"""Package the wheels of a non-primary torch series into ONE neutrally named ZIP for the GitHub release, and check such a ZIP.

    make_wheel_archive.py create OUT.zip WHEEL...   store the wheels under their own names, without directories, in a reproducible order and with fixed timestamps
    make_wheel_archive.py collect --manifest compatibility.json --version X.Y.Z --parts DIR --out DIR   build every manifest archive from the wheels found under DIR
    make_wheel_archive.py verify ZIP [--expect NAME ...] [--extract DIR]   check names and members (and unpack the wheels for inspection or installation)

Why: GitHub normalizes release-asset file names, and a wheel's local version segment (``vllm_boltccl-0.4.0+torch2.13-...whl``) contains ``+``. The archive name uses only
``[A-Za-z0-9._-]``, and the wheels inside keep their exact, valid names, so ``pip install --no-deps <extracted wheel>`` works. PyPI never receives these wheels or the archive.
"""
import argparse
import hashlib
import os
import re
import sys
import time
import zipfile

ARCHIVE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.zip")
LOCAL_WHEEL = re.compile(r"(?:torch|vllm|exo)_boltccl-\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?\+torch\d+\.\d+-cp3\d+-cp3\d+-(?:manylinux_[0-9_]+_x86_64(?:\.manylinux_[0-9_]+_x86_64)*|macosx_\d+_\d+_arm64)\.whl")


def fixed_time():
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "315532800"))
    t = time.gmtime(max(epoch, 315532800))  # ZIP cannot store dates before 1980
    return t[:6]


def create(out, wheels):
    names = sorted(os.path.basename(w) for w in wheels)
    if len(set(names)) != len(names):
        sys.exit("duplicate wheel names")
    if not ARCHIVE_NAME.fullmatch(os.path.basename(out)):
        sys.exit(f"archive name {os.path.basename(out)!r} must match [A-Za-z0-9._-]+.zip")
    bad = [n for n in names if not LOCAL_WHEEL.fullmatch(n)]
    if bad:
        sys.exit(f"not secondary-series wheels of a BoltCCL adapter (a local +torchX.Y version is required): {bad}")
    by_name = {os.path.basename(w): w for w in wheels}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for n in names:
            info = zipfile.ZipInfo(n, date_time=fixed_time())
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            z.writestr(info, open(by_name[n], "rb").read())
    print(f"{out}: {len(names)} wheels")


def verify(path, expect=None, extract=None):
    problems = []
    if not ARCHIVE_NAME.fullmatch(os.path.basename(path)):
        problems.append(f"archive name {os.path.basename(path)!r} has characters outside [A-Za-z0-9._-]")
    z = zipfile.ZipFile(path)
    names = z.namelist()
    if any("/" in n or n.endswith("/") for n in names):
        problems.append("the archive contains directories; the wheels must be stored at the top level")
    for n in names:
        if not LOCAL_WHEEL.fullmatch(n):
            problems.append(f"member {n!r} is not a secondary-series adapter wheel name")
    if expect is not None and sorted(names) != sorted(expect):
        problems.append(f"members {sorted(names)} differ from the expected {sorted(expect)}")
    versions = {n.split("-")[1] for n in names}
    if len(versions) > 1:
        problems.append(f"the wheels have different versions: {sorted(versions)}")
    if problems:
        return problems, {}
    digests = {n: hashlib.sha256(z.read(n)).hexdigest() for n in sorted(names)}
    if extract:
        os.makedirs(extract, exist_ok=True)
        for n in names:
            with open(os.path.join(extract, n), "wb") as f:
                f.write(z.read(n))
    return [], digests


def collect(manifest, version, parts, out):
    """Build each ``secondary_wheel_archives`` entry from the loose local-version wheels under ``parts`` (one directory level). Returns the archives written.
    Every manifest wheel must be present exactly once and no local-version wheel may be left over: a mismatch between the workflow's build matrix and the manifest fails here."""
    import glob
    import json
    m = json.load(open(manifest))
    found = {}
    for w in glob.glob(os.path.join(parts, "*", "*.whl")) + glob.glob(os.path.join(parts, "*.whl")):
        if "+" in os.path.basename(w):
            if os.path.basename(w) in found:
                sys.exit(f"{os.path.basename(w)} was built twice")
            found[os.path.basename(w)] = w
    written, used = [], set()
    os.makedirs(out, exist_ok=True)
    for entry in m.get("secondary_wheel_archives", []):
        inner = sorted(t.format(version=version) for t in entry["wheels"])
        missing = [n for n in inner if n not in found]
        if missing:
            sys.exit(f"{entry['name']}: wheels that the build did not produce: {missing}")
        target = os.path.join(out, entry["name"].format(version=version))
        create(target, [found[n] for n in inner])
        problems, _ = verify(target, inner)
        if problems:
            sys.exit(f"{target}: {problems}")
        used.update(inner)
        written.append(target)
    left = sorted(set(found) - used)
    if left:
        sys.exit(f"local-version wheels that no manifest archive lists (they would be lost or shipped loose): {left}")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create"); c.add_argument("out"); c.add_argument("wheels", nargs="+")
    k = sub.add_parser("collect"); k.add_argument("--manifest", required=True); k.add_argument("--version", required=True); k.add_argument("--parts", required=True); k.add_argument("--out", required=True)
    v = sub.add_parser("verify"); v.add_argument("archive"); v.add_argument("--expect", nargs="*"); v.add_argument("--extract")
    a = ap.parse_args()
    if a.cmd == "create":
        create(a.out, a.wheels)
        return
    if a.cmd == "collect":
        for z in collect(a.manifest, a.version, a.parts, a.out):
            print(z)
        return
    problems, digests = verify(a.archive, a.expect, a.extract)
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit(1)
    for n, d in digests.items():
        print(f"{d}  {n}")


if __name__ == "__main__":
    main()
