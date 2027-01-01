# The BoltCCL ecosystem

BoltCCL is a family of four projects that let machines with different operating systems and accelerators work together over TCP, including a direct Thunderbolt 4 link. One runtime does the communication; three independent adapters connect it to PyTorch, vLLM and exo.

```text
 Applications / frameworks
          |
          +-- PyTorch ------- torch-boltccl --+
          |                                 |
          +-- vLLM ---------- vllm-boltccl ---+--->  libboltccl  --->  TCP / Thunderbolt 4
          |                                 |
          +-- exo ----------- exo-boltccl ----+
```

| Project | What it is | Use it when | Documentation | Source |
|---|---|---|---|---|
| boltccl | the runtime (libboltccl): C++17 library, stable C ABI v2, TCP transport, point-to-point and collectives, CUDA and Metal-shared memory providers | you program against BoltCCL from C or C++ | [docs](https://boltccl.tensorsofthewall.com/en/latest/) | [GitHub](https://github.com/tensorsofthewall/boltccl) |
| torch-boltccl | a PyTorch `torch.distributed` backend named `"boltccl"` | you run PyTorch collectives, point-to-point or DDP across machines | [docs](https://boltccl.tensorsofthewall.com/projects/torch/en/latest/) | [GitHub](https://github.com/tensorsofthewall/torch-boltccl) |
| vllm-boltccl (this project) | a vLLM platform plugin with its own bundled backend | you serve a vLLM model as a pipeline across a CUDA node and a Mac (or CPU node) | [docs](https://boltccl.tensorsofthewall.com/projects/vllm/en/latest/) | [GitHub](https://github.com/tensorsofthewall/vllm-boltccl) |
| exo-boltccl | an exo pipeline data plane for MLX activations | you run exo pipeline-parallel generation across a Mac and a Linux CUDA host | [docs](https://boltccl.tensorsofthewall.com/projects/exo/en/latest/) | [GitHub](https://github.com/tensorsofthewall/exo-boltccl) |

## How the pieces fit

- **libboltccl never depends on a framework.** It knows nothing about models, placement or machine-learning libraries.
- **Adapters depend on libboltccl, and only on libboltccl.** Each adapter statically links the BoltCCL it was built with, so the wheels you install contain the runtime. You do not install boltccl separately to use an adapter.
- **Adapters are independent of each other.** torch-boltccl, vllm-boltccl and exo-boltccl do not import, link or require one another. vllm-boltccl ships its own minimal c10d backend over the C ABI; it does not use torch-boltccl. (vllm-boltccl has an optional compatibility mode, `VLLM_BOLTCCL_PROCESS_GROUP=torch-boltccl`, that uses a separately installed torch-boltccl instead; it is never the default and never required.)
- **Each adapter owns only its framework glue**: dtype and device mapping, framework lifecycle hooks and error mapping. Transport, collectives, staging and failure semantics belong to libboltccl.

## Device data path

CUDA buffers are staged through pinned host memory; Metal shared (unified) memory is handed to the transport directly. There is no direct CUDA-to-Metal DMA, and the transport is TCP, not RDMA. See the [core architecture](https://boltccl.tensorsofthewall.com/en/latest/concepts/architecture.html).

## Current versions

The current stable versions, tags and framework pins of all four projects are on the [canonical ecosystem page](https://boltccl.tensorsofthewall.com/en/latest/project/ecosystem.html), maintained in the BoltCCL documentation. They are not repeated here, because documentation built from a release tag is frozen and would go stale when another project releases. This project's own release-specific compatibility is in its [compatibility reference](../reference/compatibility.md). All four share **C ABI 2** and **wire protocol 4**; ranks that speak different wire protocols cannot communicate.

## Hosted documentation

Each project has its own site. `latest` is development documentation built from `main`; released versions appear as numbered versions (for example `v0.6.0`) and `stable` is the latest final release of that project.

## Where a change belongs

See [where should this change go?](../development/where-should-this-change-go.md)
