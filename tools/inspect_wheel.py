"""Inspect a built vllm-boltccl wheel or sdist WITHOUT importing it: required members, metadata, the compiled extension's dynamic dependencies and runtime search path.

    python tools/inspect_wheel.py dist/vllm_boltccl-*.whl|dist/vllm_boltccl-*.tar.gz [--json OUT] [--allow-local-platform]

Fails (exit 1) on: a missing module / compiled extension / metadata / licence, a wheel tag that is not valid for publication (Linux: manylinux_*, never a bare linux_*;
macOS: macosx_*_arm64) or does not match the running platform, a version that disagrees with vllm_boltccl/_version.py, development files or build-machine paths in any member,
an extension that references the build
directory (absolute RUNPATH/RPATH entries outside system library directories, or an absolute install name), or metadata that does not pin the torch series.
It also fails on a run-time dependency on libboltccl, on the BoltCCL C ABI missing from the extension (it is statically linked), on any dependency on torch-boltccl or exo-boltccl
(metadata or binary), and on a missing Metal-pairing patch. The sdist is checked for the sources of the native module and the patches.
What the wheel needs at run time is printed: the shared libraries the extension asks the loader for, and where it may look for them.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile

PATCH = "vllm_boltccl/patches/vllm-metal-0001-pluggable-pp-transport.patch"
REQUIRED = ["vllm_boltccl/__init__.py", "vllm_boltccl/_backend.py", "vllm_boltccl/patches/__init__.py", "vllm_boltccl/patches/__main__.py", "vllm_boltccl/patches/0001-generic-heterogeneous-hooks.patch", PATCH]
ADAPTERS = ("torch-boltccl", "torch_boltccl", "exo-boltccl", "exo_boltccl")
SYSTEM_DIRS = ("/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/local/cuda", "/opt/cuda", "/usr/local/lib")


def parse_tags(filename):
    """(python, abi, [platform, ...]) from a wheel file name; the platform part may be a dotted compressed set."""
    parts = os.path.basename(filename)[:-4].split("-")
    return parts[-3], parts[-2], parts[-1].split(".")


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def dynamic_info(path):
    """(needed, search_paths, install_names) of a shared object, via readelf (Linux) or otool (macOS)."""
    if sys.platform == "darwin":
        out = run(["otool", "-L", path]) or ""
        needed = [l.split()[0] for l in out.splitlines()[1:] if l.strip()]
        lc = run(["otool", "-l", path]) or ""
        rpaths = re.findall(r"cmd LC_RPATH\n\s+cmdsize \d+\n\s+path (\S+)", lc)
        ident = re.findall(r"cmd LC_ID_DYLIB\n\s+cmdsize \d+\n\s+name (\S+)", lc)
        return needed, rpaths, ident
    out = run(["readelf", "-d", path]) or ""
    needed = re.findall(r"NEEDED\)\s+Shared library: \[([^\]]+)\]", out)
    rpaths = []
    for m in re.finditer(r"\((?:RUNPATH|RPATH)\)\s+Library (?:runpath|rpath): \[([^\]]*)\]", out):
        rpaths += [p for p in m.group(1).split(":") if p]
    return needed, rpaths, []


def inspect_sdist(path, problems, report):
    t = tarfile.open(path)
    names = [m.name for m in t.getmembers() if m.isfile()]
    report["members"] = names
    top = names[0].split("/")[0] if names else ""
    prefix = "vllm_boltccl-" if top.startswith("vllm_boltccl-") else "vllm_boltccl-"
    version = top[len(prefix):] if top.startswith(prefix) else None
    for m in ["PKG-INFO", "LICENSE", "pyproject.toml", "README.md", "setup.py", "compatibility.json", "csrc/bindings.cpp", "csrc/process_group.cpp", "_packaging_readme.py"] + REQUIRED:
        if f"{top}/{m}" not in names:
            problems.append(f"missing {m}")
    pkg = t.extractfile(f"{top}/PKG-INFO").read().decode() if f"{top}/PKG-INFO" in names else ""
    for r in re.findall(r"^Requires-Dist: (.+)$", pkg, re.M):
        if any(x in r.lower().replace("_", "-") for x in ("torch-boltccl", "exo-boltccl")):
            problems.append(f"the sdist requires another adapter: {r}")
    meta_ver = re.search(r"^Version: (.+)$", pkg, re.M)
    src = re.search(r'__version__ = "([^"]+)"', t.extractfile(f"{top}/vllm_boltccl/__init__.py").read().decode()) if f"{top}/vllm_boltccl/__init__.py" in names else None
    if not (meta_ver and src and meta_ver.group(1) == src.group(1) == version):
        problems.append(f"version mismatch: file name {version}, PKG-INFO {meta_ver.group(1) if meta_ver else None}, __init__ {src.group(1) if src else None}")
    for n in names:
        rel = n[len(top) + 1:]
        if rel.startswith((".github/", "scripts/", "docs/", "examples/", "tools/", "benchmarks/", "results/")):
            problems.append(f"development file in the sdist: {rel}")
        if rel.endswith((".so", ".o", ".a", ".pyc")):
            problems.append(f"built file in the sdist: {rel}")
        private = re.findall(rb"/(?:home|Users|mnt|tmp)/[\w.\-]+", t.extractfile(n).read())
        if private:
            problems.append(f"{rel} contains private or build paths: {sorted(set(x.decode() for x in private))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wheel")
    ap.add_argument("--json", default=None)
    ap.add_argument("--allow-local-platform", action="store_true", help="accept a bare linux_* platform tag (a locally built wheel; never for publication)")
    a = ap.parse_args()
    problems, report = [], {"wheel": os.path.basename(a.wheel)}
    if a.wheel.endswith(".tar.gz"):
        inspect_sdist(a.wheel, problems, report)
        report["problems"] = problems
        print(json.dumps(report, indent=1))
        if a.json:
            json.dump(report, open(a.json, "w"), indent=1)
        sys.exit(1 if problems else 0)
    z = zipfile.ZipFile(a.wheel)
    names = z.namelist()
    report["members"] = names
    for m in REQUIRED:
        if m not in names:
            problems.append(f"missing module {m}")
    exts = [n for n in names if re.match(r"vllm_boltccl/_C\..*\.(so|pyd)$", n)]
    if len(exts) != 1:
        problems.append(f"expected exactly one compiled extension vllm_boltccl/_C.*, found {exts}")
    meta = next((n for n in names if n.endswith(".dist-info/METADATA")), None)
    if meta is None:
        problems.append("missing METADATA")
        text = ""
    else:
        text = z.read(meta).decode()
    report["requires_dist"] = re.findall(r"^Requires-Dist: (.+)$", text, re.M)
    report["requires_python"] = (re.search(r"^Requires-Python: (.+)$", text, re.M) or [None, None])[1]
    # The extension is bound to one torch minor series: the requirement must name exactly one series, and a wheel for a series other than the primary one (what the PyPI
    # wheel targets, compatibility.json binary.primary_torch_series) must carry the local version segment +torchX.Y so it cannot be mistaken for the primary wheel.
    torch_reqs = [r for r in report["requires_dist"] if re.match(r"torch\b", r) and "extra ==" not in r]
    series = None
    if len(torch_reqs) == 1:
        m = re.fullmatch(r"torch\s*(?:>=\s*(\d+)\.(\d+),\s*<\s*(\d+)\.(\d+)|<\s*(\d+)\.(\d+),\s*>=\s*(\d+)\.(\d+))", torch_reqs[0])
        if m:
            g = [int(x) for x in m.groups() if x is not None]
            if m.group(5) is not None:  # metadata normalises the specifier to "<hi,>=lo"; reorder to (lo, hi)
                g = g[2:] + g[:2]
            if g[2] == g[0] and g[3] == g[1] + 1:
                series = f"{g[0]}.{g[1]}"
    if series is None:
        problems.append(f"metadata does not bind exactly one torch minor series (torch>=X.Y,<X.(Y+1)): {report['requires_dist']}")
    else:
        report["torch_series"] = series
        version = (re.search(r"^Version: (.+)$", text, re.M) or [None, ""])[1]
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        primary = json.load(open(os.path.join(root, "compatibility.json")))["binary"]["primary_torch_series"]
        local = version.partition("+")[2]
        if series == primary and local:
            problems.append(f"the wheel targets the primary torch series {primary} but has a local version segment: {version}")
        if series != primary and local != f"torch{series}":
            problems.append(f"the wheel targets torch {series} (primary: {primary}) but its version {version!r} lacks the local segment +torch{series}")
    if any(re.match(r"vllm\b", r) and "extra ==" not in r for r in report["requires_dist"]):
        problems.append(f"the vLLM engine must not be a hard dependency (an existing environment keeps its vLLM; use the engine extra): {report['requires_dist']}")
    if "Provides-Extra: engine" not in text:
        problems.append("metadata lacks the optional 'engine' extra (vllm for a fresh Linux environment)")
    # PyPI-ready long description: markdown, and no relative link or image (they do not resolve outside the repository)
    if "Description-Content-Type: text/markdown" not in text:
        problems.append("the metadata does not declare a text/markdown long description")
    body = text.split("\n\n", 1)[1] if "\n\n" in text else ""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import _packaging_readme

    if not body.strip() or _packaging_readme.relative_targets(body):
        problems.append(f"the long description is empty or has relative links: {_packaging_readme.relative_targets(body)[:5]}")
    # standalone: no adapter is infrastructure for another
    for r in report["requires_dist"]:
        if any(a in r.lower().replace("_", "-") for a in ("torch-boltccl", "exo-boltccl")):
            problems.append(f"the wheel requires another adapter: {r}")
    py_tag, abi_tag, plats = parse_tags(a.wheel)
    report["tag"] = [py_tag, abi_tag, plats]
    want_py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if py_tag != want_py or abi_tag != want_py:
        problems.append(f"wheel python/abi tag {py_tag}/{abi_tag} != running {want_py}")
    if sys.platform == "darwin":
        if not plats or not all(re.fullmatch(r"macosx_\d+_\d+_arm64", p) for p in plats):
            problems.append(f"macOS wheel platform tag must be macosx_<major>_<minor>_arm64, got {plats}")
    elif not a.allow_local_platform:
        if not plats or not all(p.startswith("manylinux_") for p in plats):
            problems.append(f"Linux wheel platform tag must be manylinux_*, got {plats} (a bare linux_x86_64 wheel cannot be published)")
    if not any(re.fullmatch(r".*\.dist-info/licenses/LICENSE", n) or re.fullmatch(r".*\.dist-info/LICENSE", n) for n in names):
        problems.append("the licence file is not in the wheel")
    ver_in_name = os.path.basename(a.wheel).split("-")[1].partition("+")[0]  # the local segment (+torchX.Y) is not part of the source version
    ver_src = re.search(r'__version__ = "([^"]+)"', z.read("vllm_boltccl/__init__.py").decode()) if "vllm_boltccl/__init__.py" in names else None
    if not ver_src or ver_src.group(1) != ver_in_name:
        problems.append(f"wheel version {ver_in_name} != vllm_boltccl/__init__.py {ver_src.group(1) if ver_src else None}")
    for n in names:
        if re.match(r"(tests|tools|docs|examples|scripts|benchmarks|csrc|\.github)/", n) or n.endswith((".pyc", ".o", ".a", ".cpp", ".hpp")):
            problems.append(f"development file in the wheel: {n}")
        if not n.endswith((".so", ".pyc")):
            private = re.findall(rb"/(?:home|Users|mnt|tmp)/[\w.\-]+", z.read(n))
            if private:
                problems.append(f"{n} contains private or build paths: {sorted(set(x.decode() for x in private))}")
    if not any(n.endswith(".dist-info/WHEEL") for n in names):
        problems.append("missing WHEEL file")

    if len(exts) == 1:
        with tempfile.TemporaryDirectory() as d:
            z.extract(exts[0], d)
            so = os.path.join(d, exts[0])
            needed, rpaths, ident = dynamic_info(so)
            report["needed"], report["search_paths"], report["install_names"] = needed, rpaths, ident
            # BoltCCL is linked statically: no dependency on a libboltccl at run time. Metal/Foundation/libobjc (system frameworks) belong to the macOS MPS adapter only.
            boltccl_deps = [n for n in needed if "boltccl" in os.path.basename(n)]
            blob0 = open(so, "rb").read()
            for sym in (b"torch_boltccl", b"exo_boltccl"):
                if sym in blob0:
                    problems.append(f"the extension references {sym.decode()}")
            if b"boltcclSend" not in blob0:
                problems.append("the extension does not contain the statically linked BoltCCL C ABI (boltcclSend)")
            if boltccl_deps:
                problems.append(f"the extension depends on a shared libboltccl at run time: {boltccl_deps}")
            if sys.platform == "darwin":
                # PyTorch's own libraries are found through the rpath of the installed torch package and must never be vendored into this wheel; everything else must be a system library
                allowed = re.compile(r"^(/System/Library/|/usr/lib/|@rpath/(libtorch|libtorch_cpu|libtorch_python|libc10)\.dylib$)")
                for n in needed:
                    if not allowed.match(n):
                        problems.append(f"dependency outside the system libraries and PyTorch's own: {n}")
            apple = [n for n in needed if re.search(r"/(Metal|Foundation)\.framework/|libobjc", n)]
            report["metal_frameworks"] = bool(apple)
            if apple and sys.platform != "darwin":
                problems.append(f"a non-macOS wheel depends on Apple frameworks: {apple}")
            for n in apple:
                if not n.startswith("/System/Library/") and not n.startswith("/usr/lib/"):
                    problems.append(f"Apple framework dependency outside the system directories: {n}")
            for p in rpaths:
                if not (p.startswith("$ORIGIN") or p.startswith("@loader_path") or p.startswith("@executable_path") or p.startswith(SYSTEM_DIRS)):
                    problems.append(f"absolute runtime search path outside the system directories: {p}")
            for i in ident:
                if i.startswith("/") and not i.startswith(SYSTEM_DIRS):
                    problems.append(f"absolute install name {i}")
            blob = open(so, "rb").read()
            leaks = sorted({m.decode(errors="replace") for m in re.findall(rb"/(?:home|Users|mnt)/[\w.\-]+", blob)})
            report["embedded_home_paths"] = leaks
            if leaks:
                problems.append(f"the extension embeds build-machine paths: {leaks}")
    report["problems"] = problems
    print(json.dumps(report, indent=1))
    if a.json:
        json.dump(report, open(a.json, "w"), indent=1)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
