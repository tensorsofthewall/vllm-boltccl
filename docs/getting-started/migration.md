# Migrating from vllm-tbccl

**vllm-tbccl was renamed vllm-boltccl** with release 0.4.0 (BoltCCL was formerly TBCCL). The Python package you import (`vllm_tbccl`), the c10d backend name (`"tbccl"`) and every environment variable are unchanged, so your code does not change. Only the distribution name changed, and that is what pip tracks.

## Why the order matters

Both distributions install the same package directory, `vllm_tbccl/`. pip does not know that they overlap: installing one over the other leaves a mixture, and uninstalling `vllm-tbccl` afterwards deletes files that now belong to `vllm-boltccl`. **Uninstall the old distribution first, then install the new one.** There is no transitional `vllm-tbccl` release that pulls in the new name, because that would run the same clash automatically.

## Procedure

```sh
python -m pip uninstall vllm-tbccl
# install the vllm-boltccl wheel for your platform, exactly as the installation page describes
```

Then check it:

```sh
python -m vllm_tbccl.info
```

`vllm_tbccl` should print `0.4.0` and `libtbccl` should print `0.8.0`.

## What happens if both are installed

`import vllm_tbccl` stops with an error that names both distributions and the two commands above, whichever order they were installed in. Nothing is imported from the mixed directory. Repair: `python -m pip uninstall vllm-tbccl vllm-boltccl`, then install the `vllm-boltccl` wheel again. If you uninstalled only the old distribution after installing the new one over it, files of the new one were removed with it and `import vllm_tbccl` may succeed as an empty package: the same repair applies.

## What else changed in 0.4.0

- The wheels bundle BoltCCL 0.8.0 (0.3.x bundled 0.7.1; the C ABI 1 and the wire protocol 4 are unchanged; BoltCCL itself was checked for TCP interoperability between 0.7.1 and 0.8.0 on loopback, but a mixed pair of adapter releases was not tested: upgrade both hosts together).
- **vLLM stays on TCP in this release.** The wheels are built against a BoltCCL without the native RDMA transport, so no RDMA code is present and nothing changes on hosts that have the Thunderbolt-RDMA driver: see [transport policy](../guides/transport-policy.md).
- The opt-in lifecycle shutdown hooks, peer-loss handling and gather refusals developed after 0.3.1 are included (see the changelog).
