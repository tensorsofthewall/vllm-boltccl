# Installing vllm-boltccl

vllm-boltccl installs as a separate package into the environment that holds vLLM, and nothing else of the BoltCCL family: the wheel bundles its own native `boltccl` c10d backend, statically linked to BoltCCL's C ABI. It does not use or require torch-boltccl. You do not install boltccl separately.

## Supported combinations

| Pairing | vLLM | Notes |
|---|---|---|
| CUDA node and CPU node | **0.31.0** | validated on a Linux CUDA host and a Mac CPU host over Thunderbolt 4 |
| CUDA node and Metal node | **0.31.0** | needs the [`tensorsofthewall/vllm-metal`](https://github.com/tensorsofthewall/vllm-metal) at the immutable tag `v0.31.0-tbccl1` (commit `fa4f934586bc27ac974a54183237594d1dc28fc5`, upstream vllm-metal 0.31.0 plus the generic transport seam) ([Mac node](#install-a-wheel)); validated on a Linux CUDA host and a Mac Metal host over Thunderbolt 4 in both pipeline orders |

Both use pipeline parallelism with two stages (`PP=2`, `TP=1`) and two-rank groups. **Validated** means run: vLLM 0.31.0 with PyTorch 2.13.0. Other vLLM versions are not rejected by their number: the plugin checks the interfaces it needs and, for a version that was not run, prints one informative note (see [Framework compatibility](#framework-compatibility) below and the [interface table](../reference/framework-compatibility.md)).

## Which pairing do I need?

You always need a Linux CUDA node as stage 0 or 1; the question is what the Mac node runs.

| | **CUDA and CPU** | **CUDA and Metal** |
|---|---|---|
| The Mac node runs | vLLM's prebuilt macOS **CPU** wheel (0.31.0) | the **vllm-metal fork**, on the Apple GPU |
| Extra requirements | none beyond vLLM | the fork at the immutable tag `v0.31.0-tbccl1` (not upstream vllm-metal), Python 3.12, Xcode 26.2 or newer with its Metal toolchain for `./install.sh` |
| Python on the Mac | 3.12 or 3.13 | 3.12 |
| `VLLM_BOLTCCL_BACKEND` on the Mac | unset, or `torch` if vllm-metal is also installed there | `metal` |
| Choose it when | you want the simplest Mac install, or the Mac GPU is not needed | the Mac stage should use the GPU |
| Walk-through | [Quickstart](quickstart.md), last section | [Quickstart](quickstart.md) |

Both are validated for PP=2, TP=1 with Qwen3-0.6B ([validated configurations](../project/validated-configurations.md)). Do **not** install an unmodified upstream vllm-metal for the Metal pairing: it lacks the transport seam.

**Which machine runs which command.** The commands under "Install a wheel" are per node: the Linux block on the Linux CUDA node, one of the two Mac blocks on the Mac. Each node has its own Python environment, and in each one **the same environment holds vLLM and vllm-boltccl** (`.venv` on Linux; `.venv` or `vllm-metal/.venv-vllm-metal` on the Mac). Install the same vllm-boltccl version on both nodes.

## Requirements

| | Linux x86-64 (CUDA node) | macOS arm64 (CPU or Metal node) |
|---|---|---|
| Python | **3.12 or 3.13** (wheels `cp312` and `cp313`) | **3.12** for the Metal pairing (vllm-metal 0.31.0 and vLLM's macOS wheel are CPython 3.12); 3.12 or 3.13 for the CPU pairing |
| PyTorch | the CUDA 13 build (`+cu130`) of the series your wheel was built for (2.13 validated, 2.14 for the PyPI wheel); vLLM pins the exact version | the same series |
| vLLM | the one already in your environment; 0.31.0 is the validated version; from PyPI | 0.31.0, the prebuilt macOS wheel that vllm-metal's installer uses |
| Wheel | `manylinux_2_27_x86_64` | `macosx_14_0_arm64` |
| Tools | uv 0.13.4 or later, pip 26.2.2 or later and certifi 2026.10.19 or later (the October 2026 emSign CA removal; see the [security policy](https://boltccl.tensorsofthewall.com/en/latest/project/security-policy.html)). The wheel contains no CA bundle | same |

```{warning}
The Linux wheel is linked against `libtorch_cuda.so` and `libc10_cuda.so`: it needs the **CUDA 13 build of PyTorch**, which is what vLLM installs when you use the `cu130` index below. A CPU-only PyTorch for Linux does not work. Use one torch version in the whole environment, install the wheel with `--no-deps` and never use `--reinstall`, which rewrites torch.
```

## Install a wheel

The 0.4.0 wheels (`cp312` and `cp313`) and sdist are attached to the GitHub release [`v0.4.0`](https://github.com/tensorsofthewall/vllm-boltccl/releases/tag/v0.4.0). They are not published on PyPI or TestPyPI.

**Planned: PyPI.** The wheels are prepared for publication on PyPI (Linux x86_64 and macOS arm64, CPython 3.12 and 3.13; no source distribution, because the extension builds only against an installed BoltCCL), but the project is not yet published there. Until a release says otherwise, use the GitHub-release wheels above. After the first PyPI release the install into an environment that already has vLLM will be `uv pip install vllm-boltccl` (it never installs or replaces vLLM or PyTorch; the PyPI wheel is built for the PyTorch 2.14 series and is refused at import by any other series), and for a fresh Linux environment `uv pip install "vllm-boltccl[engine]"` also installs a vLLM from the audited range (`>=0.31,<0.37`, which brings the PyTorch that vLLM pins). On a Mac neither installs vLLM (vLLM has no macOS wheel on PyPI: keep using its macOS wheel or the vllm-metal installer as described below), and the Metal pairing still needs the vllm-metal fork at its immutable tag. Transport stays TCP: a native request (`BOLTCCL_TRANSPORT=native`) fails closed in this release.

```{warning}
0.2.0rc1 (superseded) derived the CUDA and Metal row order from the scheduler output and could exchange activations between concurrent requests; use 0.2.0rc2 or later for that pairing (see the [changelog](https://github.com/tensorsofthewall/vllm-boltccl/blob/main/CHANGELOG.md)).
```

Every command names its environment (`.venv/bin/python`), so nothing needs to be activated, and the environment that holds vLLM is also the one that must hold vllm-boltccl. Both go into the same environment on each node. The wheels of the primary (PyTorch 2.14) series on the release have the plain version, for example `vllm_boltccl-0.4.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`. The wheels for the validated PyTorch 2.13 series have the local version `0.4.0+torch2.13`, and GitHub normalizes the `+` of a release-asset name, so they are attached only inside ZIP archives with neutral names (`vllm-boltccl-0.4.0-torch2.13-linux-x86_64-wheels.zip`, `...-macos-arm64-wheels.zip`) that hold the wheels under their exact names. The commands below download the archive and `SHA256SUMS`, verify the checksum, unzip and install the wheel without dependencies (nothing in the environment is replaced). PyPI never carries these wheels. Replace `0.4.0`/`cp312` for another release or interpreter (the CUDA and CPU pairing also has `cp313` wheels).

### Linux CUDA node (both pairings)


```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "vllm==0.31.0" --torch-backend cu130
curl -fsSLO https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/vllm-boltccl-0.4.0-torch2.13-linux-x86_64-wheels.zip -O https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/SHA256SUMS
grep " vllm-boltccl-0.4.0-torch2.13-linux-x86_64-wheels.zip$" SHA256SUMS | sha256sum -c -
unzip -o vllm-boltccl-0.4.0-torch2.13-linux-x86_64-wheels.zip -d wheels-torch2.13
uv pip install --python .venv/bin/python --no-deps wheels-torch2.13/vllm_boltccl-0.4.0+torch2.13-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
.venv/bin/python -m vllm_boltccl.info
```

`--torch-backend cu130` makes `uv pip` take PyTorch (2.13.0+cu130, the version vLLM 0.31.0 pins) from the CUDA 13 index. It is a preview feature of uv; if your uv rejects it, the equivalent explicit index is `uv pip install --python .venv/bin/python "vllm==0.31.0" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match`.

### Mac node, CUDA and CPU pairing (no vllm-metal fork)


```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0%2Bcpu-cp312-cp312-macosx_11_0_arm64.whl
curl -fsSLO https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip -O https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/SHA256SUMS
grep " vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip$" SHA256SUMS | shasum -a 256 -c -
unzip -o vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip -d wheels-torch2.13
uv pip install --python .venv/bin/python --no-deps wheels-torch2.13/vllm_boltccl-0.4.0+torch2.13-cp312-cp312-macosx_14_0_arm64.whl
.venv/bin/python -m vllm_boltccl.info
```

The first wheel is the prebuilt macOS CPU build of vLLM 0.31.0 that vllm-metal's installer also uses.

### Mac node, CUDA and Metal pairing: vllm-metal installation

Install uv 0.13.4 or later first (`brew install uv`, or see the [uv documentation](https://docs.astral.sh/uv/getting-started/installation/)): the `scripts/lib.sh` of the immutable tag installs uv 0.9.18 when it finds no uv, and that version trusts the emSign root revoked in October 2026. With uv already installed the installer leaves it alone. Then install the vllm-metal fork at the immutable tag (vllm-metal 0.31.0 plus the generic transport seam, commit `fa4f934586bc27ac974a54183237594d1dc28fc5`; no patch step) with the installer **in that checkout**. It creates a Python 3.12 environment at `vllm-metal/.venv-vllm-metal`, installs the prebuilt vLLM 0.31.0 macOS wheel and the fork editable, and builds the fork's Metal artifacts (this needs a macOS SDK 26.2 or newer, that is Xcode 26.2 or newer, and its Metal toolchain; the installer downloads the toolchain component with `xcodebuild` if it is missing, and refuses an older SDK before compiling). The fork is installed editable, so the checkout must stay where it is: the compiled paged-attention extension and four `.metallib` files are built into its `vllm_metal/metal/` directory. There is no prebuilt public wheel of the fork: the source checkout below is the supported method, and nothing in these instructions relies on a temporary CI build artifact. Then add vllm-boltccl to that same environment:

```sh
git clone --branch v0.31.0-tbccl1 --depth 1 https://github.com/tensorsofthewall/vllm-metal.git
(cd vllm-metal && ./install.sh)
curl -fsSLO https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip -O https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/SHA256SUMS
grep " vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip$" SHA256SUMS | shasum -a 256 -c -
unzip -o vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip -d wheels-torch2.13
uv pip install --python vllm-metal/.venv-vllm-metal/bin/python --no-deps wheels-torch2.13/vllm_boltccl-0.4.0+torch2.13-cp312-cp312-macosx_14_0_arm64.whl
vllm-metal/.venv-vllm-metal/bin/python -m vllm_boltccl.info
```

This procedure was exercised from an empty directory on a Mac (macOS 26.5, Xcode SDK 26.5): `./install.sh` built `_paged_ops.cpython-312-darwin.so` and the four metallibs (`paged_attention_v2_kern`, `gdn_kern`, `paged_mla_kern`, `paged_attention_nax_kern`), and the environment held vLLM 0.31.0, vllm-metal 0.31.0, MLX 0.32.1 and PyTorch 2.13.0. To check the build of your own installation, without loading a model:

```sh
vllm-metal/.venv-vllm-metal/bin/python - <<'PY'
from vllm_metal.metal import build
print(build.output_path().exists(), all(build.metallib_path(n).exists() for n in (*build.METALLIB_NAMES, build.NAX_METALLIB_NAME)))
PY
```

It prints `True True` when the extension and all four metallibs exist. If an artifact is missing, vllm-metal stops at startup with `Prebuilt native extension not found`; rerun `./install.sh` in the checkout and read its build output.

```{warning}
The inherited upstream vllm-metal instructions (the Homebrew formula and the `curl ... | bash` installer from the upstream README) install the **unmodified** upstream vllm-metal, which lacks the transport seam, and `./install.sh --stable`/`--dev` outside a checkout does the same. Run `./install.sh` without arguments from the tagged checkout, as above. The fork is pinned by tag, never by branch. The patch shipped in this package is a reference copy of the same change ([patch workflow](../guides/patches.md)).
```

macOS asks, the first time a new Python interpreter listens on the network, whether to allow incoming connections; allow it, otherwise the Mac node waits silently for the pipeline peer.

## Framework compatibility

| | vLLM | PyTorch |
|---|---|---|
| Tested (run) | 0.31.0 | 2.13.0 |
| Supported prebuilt binary | PyPI wheel for the PyTorch 2.14 series (the series vLLM 0.36.0 pins); GitHub-release wheels with the local version `+torch2.13` for the 2.13 series, inside ZIP archives (download, verify, unzip, install). A wheel refuses any other series before it is loaded. Not yet built or published | the same |
| Source-audited (read, not run) | 0.36.0 (CUDA-CUDA and CUDA-CPU; CUDA-Metal is currently incompatible with this integration on 0.34 and later, including 0.36.0) | 2.14 |
| Source-build / best effort | the declared best-effort range `>=0.31.0,<0.37.0`: versions in it that are neither validated nor audited (0.32 to 0.35) were not run and are not established by the endpoints; interfaces are checked when the platform starts | any series you build against (see below), untested beyond the above |
| Currently incompatible | no vLLM version as such; CUDA-Metal pipelines on vLLM 0.34 and later, including 0.36.0 (the Metal route is built on the V1 model runner, which vLLM removed in 0.34; refused at start-up) | a wheel against another series than it was built for |
| Best effort | any other vLLM: used when the required interfaces are present, with one informative note (not a validation) | |

The validated CUDA-Metal route is vLLM 0.31.0 with PyTorch 2.13 and the vllm-metal fork tag `v0.31.0-tbccl1`; its wheels are the `+torch2.13` ones, taken out of the ZIP archive as in the commands above. Versions are *validated* or *recommended*, not *required*: vllm-boltccl does not pin vLLM, and it never changes the vLLM or PyTorch that is installed. The details and the interface table are in [framework compatibility](../reference/framework-compatibility.md); the exact reference environments are in [reference environments](../reference/reference-environments.md).

### Into an environment that already has vLLM

Install only the wheel, without dependencies, so nothing is upgraded or downgraded:

```sh
uv pip install --python .venv/bin/python --no-deps <wheel-url-for-your-PyTorch-series>
.venv/bin/python -m vllm_boltccl.info
```

If `torch` in that environment is a different minor series than the wheel was built for, the import fails with a message naming both and nothing is loaded; use the wheel for your series or build against your PyTorch (next section). With a vLLM that lacks an interface vllm-boltccl needs, the start-up error names the missing interface and the vLLM version.

### Into a new clean environment

The commands above under "Linux CUDA node" create one. Planned, not yet published on PyPI: with the PyPI wheel the single command for Linux will be `uv pip install "vllm-boltccl[engine]"`. Until then install vLLM first and the wheel with `--no-deps`, as shown.

### Build against the PyTorch you have

A source build takes the torch series from the torch it is built against and declares exactly that series, so pip never replaces it:

```sh
BOLTCCL_ROOT=<installed boltccl prefix> uv pip install --python .venv/bin/python --no-build-isolation --no-deps .
```

A build for a series other than the primary one (2.14) gets the local version `+torchX.Y` (for example `0.4.0+torch2.13`). `BOLTCCL_ROOT` must be a TCP-only BoltCCL prefix (the plain release archive), and the build uses the compiler and CUDA toolkit of your machine.

### If it does not start

| Message | Meaning | What to do |
|---|---|---|
| `native module was built for torch X.Y ... NOT loaded` | the wheel was built for another PyTorch minor series | install the wheel for your series, or build against your PyTorch (above) |
| `the installed vLLM (...) lacks what the cuda platform needs: ...` | a required vLLM interface is missing in this version | use a version from the [table](../reference/framework-compatibility.md), or report the missing interface |
| an informative note that vLLM X is not validated | the version was not run; the interfaces are present | nothing is wrong; report results |
| `BOLTCCL_TRANSPORT=native is not available` | vllm-boltccl is TCP-only in this release | unset `BOLTCCL_TRANSPORT` or set it to `tcp`; native RDMA is provided by torch-boltccl and exo-boltccl |

## Check the installation

```sh
.venv/bin/python -m vllm_boltccl.info
```

(on a Metal Mac use `vllm-metal/.venv-vllm-metal/bin/python`) prints the versions of every layer as JSON: the package, torch (running and built-with), the bundled libboltccl, the **C ABI** and **wire protocol**, the devices, and `process_group` (`native` by default). `registered` is `false` in a plain Python process: the `boltccl` backend is registered when the plugin activates inside vLLM. The libboltccl version shown is the package version of the BoltCCL that the wheel bundles (`0.9.0` for the 0.4.0 wheels; the release-candidate suffix is not part of that field). Every machine of a job must report the same wire protocol. Then `VLLM_BOLTCCL_ENABLE=1 .venv/bin/python -c "from vllm.platforms import current_platform; print(type(current_platform).__name__)"` prints `BoltcclCudaPlatform` on a CUDA node (verified on a clean install). `vllm --version` does not activate platforms and shows nothing about the plugin; a running `vllm serve` logs `Platform plugin boltccl is activated`.

## Build from source

For developers only: building is needed only without a matching wheel or to change the code, and is not part of installing the wheel. Native module and BoltCCL are build-time inputs:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "vllm==0.31.0" --torch-backend cu130            # or the vLLM you already use
BOLTCCL_ROOT=<installed boltccl prefix> uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
```

`BOLTCCL_ROOT` is an installed BoltCCL prefix (a [release archive](https://boltccl.tensorsofthewall.com/en/latest/getting-started/install.html) works). A wheel needs no BoltCCL install at all.

## After upgrading BoltCCL

Because the wheel bundles BoltCCL, upgrading means installing a newer vllm-boltccl wheel on **every** machine of the job. Ranks built against different wire protocols cannot connect; check with `python -m vllm_boltccl.info` on each.
