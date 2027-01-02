<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="branding/lockups/vllm-boltccl-horizontal-dark.svg">
    <img src="branding/lockups/vllm-boltccl-horizontal-light.svg" alt="vllm-boltccl" height="72">
  </picture>
</h1>

[![docs](https://github.com/tensorsofthewall/vllm-boltccl/actions/workflows/docs.yml/badge.svg)](https://github.com/tensorsofthewall/vllm-boltccl/actions/workflows/docs.yml) [![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE) [![release](https://img.shields.io/github/v/release/tensorsofthewall/vllm-boltccl?label=release)](https://github.com/tensorsofthewall/vllm-boltccl/releases)

vllm-boltccl is an out-of-tree [vLLM](https://github.com/vllm-project/vllm) platform plugin that lets one vLLM pipeline span machines with different accelerators, for example a Linux host with an NVIDIA GPU and a Mac with Apple silicon, joined by a direct Thunderbolt 4 link or any TCP network, with no NCCL data path. It carries vLLM's device-group communication (and, with [vllm-metal](https://github.com/vllm-project/vllm-metal), its pipeline activations) over [BoltCCL](https://github.com/tensorsofthewall/boltccl).

> **Status:** **0.4.0** (experimental). 0.2.0rc1 had a correctness defect for CUDA and Metal pipelines under concurrent requests (row order between the stages); it is fixed since 0.2.0rc2, see the [changelog](CHANGELOG.md). Do not use 0.2.0rc1.
>
> **vllm-boltccl was formerly vllm-tbccl** (BoltCCL was formerly TBCCL): the import package, backend name and environment variables changed too; see [migrating](docs/getting-started/migration.md) before installing over an existing vllm-tbccl. vLLM stays on **TCP** in this release; the experimental native RDMA transport of BoltCCL is not used ([transport policy](docs/guides/transport-policy.md)).

vllm-boltccl is **standalone**: the wheel carries its own small native c10d backend, statically linked to libboltccl's stable C ABI. It owns no transport or algorithm, and it does **not** use or require torch-boltccl (or any other BoltCCL adapter).

```text
vLLM  ->  vllm-boltccl (platform plugin + bundled "boltccl" c10d backend)  ->  libboltccl  ->  TCP / Thunderbolt 4
```

## Supported configurations

Two-stage pipeline parallelism (`PP=2`, `TP=1`, two-rank groups) in two pairings. **The validated configuration is PP=2 and TP=1; nothing else is claimed.**

| Pairing | Linux node | Mac node | Needs the vllm-metal fork? |
|---|---|---|---|
| **A. CUDA + CPU** | vLLM 0.31.0, CUDA 13 PyTorch | vLLM 0.31.0 (CPU build for macOS) | no |
| **B. CUDA + Metal** | vLLM 0.31.0, CUDA 13 PyTorch | [`tensorsofthewall/vllm-metal`](https://github.com/tensorsofthewall/vllm-metal) at tag `v0.31.0-tbccl1` (vllm-metal 0.31.0 plus a generic transport seam) | **yes** |

**Framework compatibility.** Tested (run): vLLM 0.31.0 with PyTorch 2.13.0. vLLM 0.36.0 (PyTorch 2.14.0) is source-audited (read against the interfaces, not run), and CUDA-Metal pipelines are currently incompatible with this integration on 0.34 and later, including 0.36.0 (vLLM removed the V1 model runner in 0.34; a Model Runner V2 integration is post-release work). Other versions, including 0.32 and 0.33 (unvalidated compatibility candidates for CUDA-Metal, not supported configurations) and 0.35, are untested best effort, not established compatible: vllm-boltccl does not pin vLLM, never changes the vLLM or PyTorch you have, and checks the interfaces it needs when it starts. Each binary is built for one PyTorch series (PyPI wheel: 2.14; GitHub-release wheels: `+torch2.13`) and refuses another before loading; a source build uses your installed PyTorch. Details: [framework compatibility](docs/reference/framework-compatibility.md), [installation](docs/getting-started/install.md).

Release wheels for the primary PyTorch 2.14 series are named like `vllm_boltccl-0.4.0-cp312-cp312-macosx_14_0_arm64.whl`; the install commands below use the validated PyTorch 2.13 series, whose wheels (version `0.4.0+torch2.13`) are attached to the release inside ZIP archives with neutral names (GitHub normalizes the `+` of an asset name): download, verify the checksum, unzip, install with `--no-deps`.

**Which pairing?** Choose A for the simplest Mac install (no fork); choose B when the Mac stage should run on the Apple GPU through vllm-metal. Validated model: Qwen3-0.6B, over Thunderbolt 4. The stack is Python 3.12 (the primary validated interpreter on both hosts; 3.13 wheels exist for the CUDA and CPU pairing), PyTorch 2.13.x and BoltCCL C ABI 2 / wire protocol 4. Other versions warn once at plugin activation and nothing is claimed for them. Tensor parallelism above 1 and other models are not validated ([known limitations](docs/project/limitations.md)). The authoritative version table is the [current ecosystem status](https://boltccl.tensorsofthewall.com/en/latest/project/ecosystem.html) (a living page) with the ecosystem [compatibility matrix](https://boltccl.tensorsofthewall.com/en/latest/reference/compatibility-matrix.html); this repository's [compatibility page](docs/reference/compatibility.md) and [validated configurations](docs/project/validated-configurations.md) record what was run for this release.

## Installation

Prebuilt wheels, no compiler, no BoltCCL install. Every command names its environment (`.venv/bin/python`), so nothing is activated and it is always clear which environment holds vLLM and vllm-boltccl. vllm-boltccl goes into the **same** environment as vLLM on each node.

**Linux CUDA node (both pairings):**

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "vllm==0.31.0" --torch-backend cu130
curl -fsSLO https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/vllm-boltccl-0.4.0-torch2.13-linux-x86_64-wheels.zip -O https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/SHA256SUMS
grep " vllm-boltccl-0.4.0-torch2.13-linux-x86_64-wheels.zip$" SHA256SUMS | sha256sum -c -
unzip -o vllm-boltccl-0.4.0-torch2.13-linux-x86_64-wheels.zip -d wheels-torch2.13
uv pip install --python .venv/bin/python --no-deps wheels-torch2.13/vllm_boltccl-0.4.0+torch2.13-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
.venv/bin/python -m vllm_boltccl.info
```

**Mac node, pairing A (CPU):**

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0%2Bcpu-cp312-cp312-macosx_11_0_arm64.whl
curl -fsSLO https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip -O https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/SHA256SUMS
grep " vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip$" SHA256SUMS | shasum -a 256 -c -
unzip -o vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip -d wheels-torch2.13
uv pip install --python .venv/bin/python --no-deps wheels-torch2.13/vllm_boltccl-0.4.0+torch2.13-cp312-cp312-macosx_14_0_arm64.whl
.venv/bin/python -m vllm_boltccl.info
```

**Mac node, pairing B (Metal)**: install uv 0.13.4 or later first (the fork's installer would otherwise install uv 0.9.18, which trusts the emSign root revoked in October 2026), then install the fork at its immutable tag with its own installer from that checkout (it needs Xcode's command-line tools and Metal toolchain; it creates `.venv-vllm-metal` inside the checkout), then add the wheel to that same environment:

```sh
git clone --branch v0.31.0-tbccl1 --depth 1 https://github.com/tensorsofthewall/vllm-metal.git
(cd vllm-metal && ./install.sh)
curl -fsSLO https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip -O https://github.com/tensorsofthewall/vllm-boltccl/releases/download/v0.4.0/SHA256SUMS
grep " vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip$" SHA256SUMS | shasum -a 256 -c -
unzip -o vllm-boltccl-0.4.0-torch2.13-macos-arm64-wheels.zip -d wheels-torch2.13
uv pip install --python vllm-metal/.venv-vllm-metal/bin/python --no-deps wheels-torch2.13/vllm_boltccl-0.4.0+torch2.13-cp312-cp312-macosx_14_0_arm64.whl
vllm-metal/.venv-vllm-metal/bin/python -m vllm_boltccl.info
```

Do **not** use the Homebrew formula or the `curl | bash` installer from the upstream vllm-metal README for this pairing: they install the unmodified upstream vllm-metal, which has no transport seam. `--no-deps` keeps the installer from replacing vLLM or PyTorch. Details, source builds (developers only) and troubleshooting: [installing](docs/getting-started/install.md).

**Optional helper.** [`install_adapter.py`](https://boltccl.tensorsofthewall.com/en/latest/getting-started/install-adapters.html) selects and verifies the vllm-boltccl wheel for an environment in which you have already installed vLLM 0.31.0: `python3 install_adapter.py install --adapter vllm --python .venv/bin/python --device cuda` (`cpu` or `mps` on a Mac). It checks the vLLM version and the SHA-256 against the release, installs with `--no-deps`, never installs or changes vLLM, and `--dry-run` prints the manual commands. The commands above keep working without it.

## Verify the installation

`vllm_boltccl.info` (above) prints the package, torch, bundled libboltccl, C ABI and wire protocol as JSON; every machine of a job must report the same wire protocol, and `registered` is `false` in a plain process because the backend registers when the plugin activates inside vLLM. Then check that vLLM selects the BoltCCL platform plugin (Linux CUDA node, and the CPU pairing on the Mac):

```sh
VLLM_BOLTCCL_ENABLE=1 .venv/bin/python -c "from vllm.platforms import current_platform; print(type(current_platform).__name__)"
```

It prints `BoltcclCudaPlatform` on a CUDA node (a Mac in the CPU pairing prints `BoltcclCpuPlatform`; without `VLLM_BOLTCCL_ENABLE=1` it prints vLLM's own `CpuPlatform`). Without `VLLM_BOLTCCL_ENABLE=1` the plugin stays inactive and vLLM picks its own platform. On the Metal Mac vllm-metal owns the platform and vllm-boltccl attaches through the fork's transport seam: run the same check with `vllm-metal/.venv-vllm-metal/bin/python` and expect the vllm-metal platform. `vllm --version` does not activate platforms and shows nothing about the plugin. To confirm a running pipeline really uses BoltCCL, see [how do I know BoltCCL is being used?](docs/guides/verify-active.md).

## Minimal example: a PP=2 launch

On each node set, in the launching process:

```sh
export VLLM_BOLTCCL_ENABLE=1                 # vLLM loads the "boltccl" platform plugin
export BOLTCCL_LOCAL_ENDPOINT=<this-host-link-address>:0
export VLLM_HOST_IP=<this-host-link-address>
export VLLM_USE_V2_MODEL_RUNNER=0          # on both hosts of a mixed pair
```

The [quickstart](docs/getting-started/quickstart.md) is a complete, validated two-node PP=2 launch and client call (with `curl` or `examples/pp_client.py`) for both pairings. Real runs need a local model; no script downloads weights.

## Documentation

Hosted documentation: https://boltccl.tensorsofthewall.com/projects/vllm/ (`stable` is the latest final release, numbered versions are earlier releases, and `latest` is development documentation built from `main`). Build it locally with `make docs`. Start with [getting started](docs/getting-started/index.md), the [patch workflow](docs/guides/patches.md), [troubleshooting](docs/guides/troubleshooting.md) and [known limitations](docs/project/limitations.md).

Questions, feedback and what to include in a report: [getting help](https://boltccl.tensorsofthewall.com/en/latest/project/getting-help.html). The projects collect [no telemetry](https://boltccl.tensorsofthewall.com/en/latest/project/privacy.html).

## Benchmarks

Run the vLLM pipeline benchmarks (TTFT, TPOT, ITL, throughput, correctness) on your own hardware, standalone or through the BoltCCL benchmark runner: [benchmarks](docs/benchmarks/index.md). Reference measurements from one machine pair, with their limits, are in the [results](docs/benchmarks/results.md).

## Limitations

Pipeline parallelism with two stages only; one validated model; the Metal pairing needs the vllm-metal fork tag `v0.31.0-tbccl1` (vllm-metal 0.31.0 plus the transport seam); a dead worker on the headless node is **not detected by vLLM's leader** (an upstream vLLM limitation, not a BoltCCL transport failure). See [known limitations](docs/project/limitations.md).

## Development

[MAINTENANCE.md](MAINTENANCE.md) records the maintenance policy and what needs physical requalification. `CONTRIBUTING.md` explains the workflow and `AGENTS.md` the rules for the code base; the [development documentation](docs/development/index.md) covers building, testing and where a change belongs. The [code map](docs/development/code-map.md) points to the first files for each topic, and [testing](docs/development/testing.md) says which checks need a GPU, a Mac or a Thunderbolt link (most do not). Security: `SECURITY.md`. Changes for users: `CHANGELOG.md`. Releasing: `RELEASE.md`.

## License

vllm-boltccl is licensed under the Apache License, Version 2.0 (see `LICENSE`). Copyright 2026 Sandesh Bharadwaj.

## Independence

vllm-boltccl is an independent project. It is not affiliated with, sponsored by or endorsed by the vLLM project or the PyTorch Foundation. vLLM, PyTorch, CUDA, Metal and other product and company names mentioned here are trademarks of their respective owners. See [Branding and independence](docs/project/branding.md).
