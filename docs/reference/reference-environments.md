# Reference environments

Two environments are described exactly, so that a result can be reproduced. They are references, not requirements: vllm-boltccl also works with other versions on a best-effort basis ([framework compatibility](framework-compatibility.md)), and it never changes the vLLM or PyTorch you already have.

| | Validated | Source-audited (not run yet) |
|---|---|---|
| vLLM | 0.31.0 | 0.36.0 |
| PyTorch | 2.13.0 (the version vLLM 0.31.0 pins) | 2.14.0 (the version vLLM 0.36.0 pins) |
| vllm-boltccl wheel | GitHub-release wheel `0.4.0+torch2.13` (from the release's ZIP archive) | the PyPI wheel (PyTorch 2.14 series) |
| Constraints file | `constraints/vllm-0.31.0-torch-2.13.txt` | `constraints/vllm-0.36.0-torch-2.14.txt` |
| vllm-metal (Mac, Metal stage) | fork tag `v0.31.0-tbccl1` (vllm-metal 0.31.0) | none: CUDA-Metal is currently incompatible with this integration on vLLM 0.34 and later, including 0.36.0 |
| Python | 3.12 (3.13 also used) | 3.12 or 3.13 |

Only pins that are known are listed in the constraints files: the two vLLM versions and the PyTorch version each pins on PyPI. Other packages in the environment (CUDA runtime, Triton, transformers) come from vLLM's own requirements for that version and are not pinned here.

Use a constraints file with your installer, for example to create the validated environment:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -c constraints/vllm-0.31.0-torch-2.13.txt vllm
```

then install the matching vllm-boltccl wheel as described in the [installation guide](../getting-started/install.md).
