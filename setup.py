"""Build vllm_boltccl._C against an INSTALLED BoltCCL prefix (BOLTCCL_ROOT).

Never reaches into the BoltCCL source tree: only <BOLTCCL_ROOT>/include/boltccl
and the installed library are used.
"""
import glob
import json
import os
import re
import shlex
import sys

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

HERE = os.path.dirname(os.path.abspath(__file__))
SUPPORTED_C_ABI = (2,)
TESTED_WIRE_PROTOCOL = (4,)


def torch_series(version):
    m = re.match(r"(\d+)\.(\d+)", version)
    return (int(m.group(1)), int(m.group(2))) if m else None


def binary_policy():
    """(primary torch series, its requirement, this build's local-version tag) from the torch being built against. The compiled extension links torch's C++ ABI, which is only
    stable inside one minor series, so the torch requirement is that series: a source build against the user's installed torch (any series) declares ``torch>=X.Y,<X.(Y+1)``
    for exactly that torch and never asks pip to replace it. Only the primary series (compatibility.json, binary.primary_torch_series: what the PyPI wheel targets) keeps the
    plain version; a build for another series gets a local version segment (``0.4.0+torch2.13``) so it can never be confused with the primary one."""
    primary = json.load(open(os.path.join(HERE, "compatibility.json")))["binary"]["primary_torch_series"]
    built = torch_series(torch.__version__)
    if built is None:
        fail(f"cannot read the torch series from torch {torch.__version__}")
    series = f"{built[0]}.{built[1]}"
    requirement = f"torch>={series},<{built[0]}.{built[1] + 1}"
    return series, requirement, ("" if series == primary else f"+torch{series}")


def fail(msg):
    sys.exit(f"vllm-boltccl: {msg}")


def check_compatibility(root, inc):
    """Refuse a BoltCCL prefix whose C ABI this package does not support (the extension is linked statically, so the headers decide what runs)."""
    hdr = os.path.join(inc, "boltccl", "boltccl.h")
    m = os.path.isfile(hdr) and re.search(r"#\s*define\s+BOLTCCL_C_ABI_VERSION\s+(\d+)", open(hdr).read())
    if not m:
        fail(f"{hdr} does not define BOLTCCL_C_ABI_VERSION; {root} is not a BoltCCL prefix this package can build against (needs BoltCCL >= 0.6.0)")
    abi = int(m.group(1))
    if abi not in SUPPORTED_C_ABI:
        fail(f"the BoltCCL prefix {root} has C ABI {abi}; this vllm-boltccl supports C ABI {list(SUPPORTED_C_ABI)}. "
             "Point BOLTCCL_ROOT at a compatible prefix (or use a vllm-boltccl release that supports this ABI).")
    w = re.search(r"kWireProtocolVersion\s*=\s*(\d+)", open(os.path.join(inc, "boltccl", "rank_directory.hpp")).read())
    if not w:
        fail(f"cannot read the wire protocol version from {inc}/boltccl/rank_directory.hpp")
    if int(w.group(1)) not in TESTED_WIRE_PROTOCOL:
        print(f"vllm-boltccl: warning: wire protocol {w.group(1)} of this prefix has not been tested (tested: {list(TESTED_WIRE_PROTOCOL)})")
    return abi, int(w.group(1))


def find_boltccl():
    root = os.environ.get("BOLTCCL_ROOT")
    if not root:
        fail("BOLTCCL_ROOT is not set. This package is built against an installed BoltCCL and is supported as a prebuilt wheel only (Linux x86_64 manylinux with CUDA 13, "
             "macOS arm64; CPython 3.12 and 3.13): if you are installing a source distribution because no wheel matched your platform or Python, that combination is not supported. "
             "To build it yourself, point BOLTCCL_ROOT at an installed BoltCCL prefix, e.g.\n"
             "  BOLTCCL_ROOT=/path/to/boltccl-install uv pip install -e . --no-build-isolation")
    root = os.path.abspath(root)
    inc = os.path.join(root, "include")
    if not os.path.isfile(os.path.join(inc, "boltccl", "communicator.hpp")):
        fail(f"{inc}/boltccl/communicator.hpp not found; BOLTCCL_ROOT is not an installed BoltCCL prefix")

    _, wire = check_compatibility(root, inc)

    libs = []
    for libdir in ("lib", "lib64"):
        for name in ("libboltccl_c.a", "libboltccl.a"):  # static link order: the C ABI layer, then the core it wraps
            p = os.path.join(root, libdir, name)
            if os.path.isfile(p):
                libs.append(p)
        if len(libs) == 2:
            break
        libs = []
    if not libs:
        fail(f"libboltccl_c.a and libboltccl.a not both found under {root}/lib or lib64 (vllm-boltccl links the static libraries)")

    version = "unknown"
    for f in glob.glob(os.path.join(root, "lib*", "cmake", "BoltCCL", "BoltCCLConfigVersion.cmake")):
        m = re.search(r'set\(PACKAGE_VERSION "([^"]+)"\)', open(f).read())
        if m:
            version = m.group(1)
    cuda_lib = None
    for libdir in ("lib", "lib64"):
        p = os.path.join(root, libdir, "libboltccl_cuda.a")
        if os.path.isfile(p):
            cuda_lib = p
    return root, inc, libs, version, cuda_lib, wire


def exported_link_args(root, lib):
    """What a static BoltCCL needs from the system, as its pkg-config file exports it (``Libs.private``): a build with the native Verbs transport
    adds libibverbs (Linux) or librdma (macOS), a TCP-only build adds neither. A shared libboltccl records its own dependencies, so nothing is
    added for one. ``Requires.private`` is not followed. Returns (library names, library directories, other linker arguments)."""
    libraries, library_dirs, other = [], [], []
    if not lib.endswith(".a"):
        return libraries, library_dirs, other
    for pc in sorted(glob.glob(os.path.join(root, "lib*", "pkgconfig", "boltccl.pc"))):
        m = re.search(r"^Libs\.private:(.*)$", open(pc).read(), re.M)
        for arg in shlex.split(m.group(1)) if m else []:
            if "${" in arg:
                fail(f"{pc}: Libs.private uses a pkg-config variable ({arg}), which this setup.py does not expand")
            if arg.startswith("-l"):
                libraries.append(arg[2:])
            elif arg.startswith("-L"):
                library_dirs.append(arg[2:])
            else:
                other.append(arg)
        break
    return libraries, library_dirs, other


def find_cudart():
    """Headers from a CUDA toolkit (CUDA_HOME); the runtime library from the copy torch
    itself ships/loads when present, so there is exactly one cudart in the process."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    if torch.version.cuda is None:
        return None
    site = os.path.dirname(os.path.dirname(torch.__file__))
    pip_inc = pip_lib = None
    for inc in sorted(glob.glob(os.path.join(site, "nvidia", "cu*", "include"))):
        libdir = os.path.join(os.path.dirname(inc), "lib")
        if glob.glob(os.path.join(libdir, "libcudart.so*")):
            pip_inc, pip_lib = inc, libdir
    inc = None
    for cand in (os.path.join(CUDA_HOME, "include") if CUDA_HOME else None, pip_inc):
        if cand and os.path.isfile(os.path.join(cand, "crt", "host_defines.h")):
            inc = cand
            break
    libdir = pip_lib or (os.path.join(CUDA_HOME, "lib64") if CUDA_HOME else None)
    return (inc, libdir) if inc and libdir else None


# Metadata-only commands (sdist, egg_info, dist_info) need the source list but no BoltCCL: the sdist can be produced anywhere and built where a prefix exists.
METADATA_ONLY = any(c in sys.argv for c in ("sdist", "egg_info", "dist_info"))


def configure():
    root, inc, libs, boltccl_version, cuda_lib, wire_protocol = find_boltccl()
    print("vllm-boltccl: using BoltCCL %s from %s (%s)" % (boltccl_version, root, ", ".join(os.path.basename(l) for l in libs)))

    include_dirs = [inc]
    library_dirs = []
    libraries = []
    objects = list(libs)  # C ABI layer first, then the core it wraps
    macros = [("VLLM_BOLTCCL_LINKED_BOLTCCL_VERSION", f'"{boltccl_version}"'), ("VLLM_BOLTCCL_WIRE_PROTOCOL", str(wire_protocol))]
    link_args = ["-pthread"]

    cudart = find_cudart() if cuda_lib else None
    if cuda_lib and cudart:
        cuda_inc, cuda_libdir = cudart
        print(f"vllm-boltccl: CUDA enabled (boltccl_cuda + cudart from {cuda_libdir})")
        include_dirs.append(cuda_inc)
        library_dirs.append(cuda_libdir)
        cudart_so = sorted(glob.glob(os.path.join(cuda_libdir, "libcudart.so.*")))[0]
        objects = [libs[0], cuda_lib, *libs[1:]]  # boltccl_cuda depends on the core
        libraries += ["c10_cuda", "torch_cuda"]
        # The runtime path must not name the build directory: relative to the installed package when cudart comes from the pip nvidia/ tree next to it
        # (the layout every torch wheel uses), else the absolute system CUDA directory. The extension is linked by distutils with an argument list, no shell, so `$ORIGIN` is literal.
        site = os.path.dirname(os.path.dirname(__import__("torch").__file__))
        if os.path.commonpath([cuda_libdir, site]) == site:
            rpath = "$ORIGIN/" + os.path.relpath(cuda_libdir, os.path.join(site, "vllm_boltccl"))
        else:
            rpath = cuda_libdir
        link_args += [f"-Wl,-rpath,{rpath}", cudart_so]
        macros.append(("VLLM_BOLTCCL_WITH_CUDA", "1"))
    else:
        print("vllm-boltccl: CUDA disabled (needs BoltCCL's boltccl_cuda component and a CUDA-enabled torch)")

    sanitize = os.environ.get("VLLM_BOLTCCL_SANITIZE")  # e.g. "address,undefined" or "thread"
    compile_args = ["-O1", "-g", "-fno-omit-frame-pointer", f"-fsanitize={sanitize}"] if sanitize else ["-O2"]
    # Keep the build machine's directory layout out of the binary (assert/__FILE__ strings): sources, the torch headers and the BoltCCL prefix get neutral prefixes.
    _torch_dir = os.path.dirname(os.path.abspath(__import__("torch").__file__))
    compile_args += [f"-ffile-prefix-map={HERE}=vllm-boltccl", f"-ffile-prefix-map={_torch_dir}=torch", f"-ffile-prefix-map={root}=boltccl-prefix",
                     f"-ffile-prefix-map={__import__('sysconfig').get_paths()['include']}=python"]
    if sanitize:
        link_args.append(f"-fsanitize={sanitize}")
        print(f"vllm-boltccl: sanitizer build ({sanitize})")

    if sys.platform == "darwin":
        link_args.append("-Wl,-S")  # no debug map: ld would record the absolute path of every object file in the build directory

    # After the static BoltCCL libraries on the link line, which is where distutils puts `libraries`.
    extra_libraries, extra_library_dirs, extra_args = exported_link_args(root, libs[0])
    native_core = any(re.match(r"(ibverbs|rdma)$", l) for l in extra_libraries) or any(re.search(r"ibverbs|librdma", a) for a in extra_args)
    if native_core:
        # vllm-boltccl keeps TCP in this release: its wheels are built against a BoltCCL without the native Verbs transport, so no RDMA code is linked and
        # BOLTCCL_TRANSPORT=native fails closed. A prefix with the native transport would silently add it (and a hard libibverbs dependency).
        if os.environ.get("VLLM_BOLTCCL_ALLOW_NATIVE_CORE") != "1":
            fail(f"the BoltCCL prefix {root} was built with the native Verbs transport (Libs.private: {' '.join(extra_libraries + extra_args)}). "
                 "vllm-boltccl keeps TCP for vLLM in this release: build against the TCP-only release archive (boltccl-<version>-<platform>.tar.gz, not the -native one), "
                 "or set VLLM_BOLTCCL_ALLOW_NATIVE_CORE=1 to build an unqualified native-capable extension on purpose "
                 "(then set BOLTCCL_TRANSPORT=tcp in every vLLM process to keep TCP).")
        print("vllm-boltccl: WARNING: building against a native-capable core (VLLM_BOLTCCL_ALLOW_NATIVE_CORE=1); this is not a qualified configuration")
        macros.append(("VLLM_BOLTCCL_CORE_NATIVE", "1"))
    libraries += extra_libraries
    library_dirs += extra_library_dirs
    link_args += extra_args

    return dict(include_dirs=include_dirs, library_dirs=library_dirs, libraries=libraries, extra_objects=objects, define_macros=macros,
                extra_compile_args=compile_args + ["-Wall"], extra_link_args=link_args)


sources = sorted(glob.glob(os.path.join("csrc", "*.cpp")))
ext = CppExtension(name="vllm_boltccl._C", sources=sources, **({} if METADATA_ONLY else configure()))


def _long_description():
    sys.path.insert(0, HERE)
    import _packaging_readme

    version = re.search(r'__version__ = "([^"]+)"', open(os.path.join(HERE, "vllm_boltccl", "__init__.py")).read()).group(1)
    return _packaging_readme.long_description(open(os.path.join(HERE, "README.md"), encoding="utf-8").read(), version, os.environ.get("VLLM_BOLTCCL_README_REF", ""))


class BuildExtWithInfo(BuildExtension):
    """Also record which torch this binary was built for in ``vllm_boltccl/_build_info.py``, so the package can refuse a mismatched torch BEFORE importing the extension."""

    def run(self):
        super().run()
        if METADATA_ONLY:
            return
        target = os.path.join(HERE, "vllm_boltccl") if self.inplace else os.path.join(self.build_lib, "vllm_boltccl")
        os.makedirs(target, exist_ok=True)
        with open(os.path.join(target, "_build_info.py"), "w") as f:
            f.write('"""Written by setup.py at build time: the torch this extension was built for."""\n'
                    f"BUILT_WITH_TORCH = {torch.__version__!r}\n")


SERIES, TORCH_REQUIREMENT, LOCAL_TAG = binary_policy()
print(f"vllm-boltccl: built against torch {torch.__version__}: requirement {TORCH_REQUIREMENT!r}" + (f", local version {LOCAL_TAG}" if LOCAL_TAG else " (the primary series: plain version)"))

setup(
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtWithInfo},
    install_requires=[TORCH_REQUIREMENT],
    options={"egg_info": {"tag_build": LOCAL_TAG}} if LOCAL_TAG else {},
    long_description=_long_description(),
    long_description_content_type="text/markdown",
)
