# Transport policy (TCP in this release)

vLLM-BoltCCL 0.4.0 carries vLLM's pipeline traffic over **TCP only**. BoltCCL 0.8.0 has an experimental native RDMA transport for Thunderbolt hosts with the separately installed Thunderbolt-RDMA driver, and the other adapters (Torch-BoltCCL, Exo-BoltCCL) can use it. vLLM does not, because the multi-communicator setup vLLM needs (a hub of several communicators over one native link) has not been qualified for release.

## How it is enforced

No environment variable is set or changed by the package, and none is needed:

- The release wheels link a BoltCCL built **without** the native Verbs transport. They contain no RDMA code and no dependency on `libibverbs`, so the wheels import and run identically on hosts with and without rdma-core or the driver.
- `BOLTCCL_TRANSPORT=native` (and any explicit native slot or Verbs option) therefore **fails closed**: creating the communicator raises an `unsupported` error, instead of silently using TCP. `tcp`, `auto` and unset all use TCP.
- `python -m vllm_boltccl.info` prints `"core": "tcp"`.

## Building from source

`BOLTCCL_ROOT` must name a BoltCCL prefix built without the native transport (the plain `boltccl-<version>-<platform>` release archive, not the `-native` one). `setup.py` reads the prefix's pkg-config `Libs.private` and **refuses** a prefix that links `libibverbs` or `librdma`, naming the fix. `VLLM_BOLTCCL_ALLOW_NATIVE_CORE=1` overrides the refusal for experiments; the resulting extension is not a qualified configuration, reports `"core": "native"`, and should be run with `BOLTCCL_TRANSPORT=tcp` in every vLLM process to keep TCP.

## Hosts with the driver active

While the Thunderbolt-RDMA driver is activated, `thunderbolt0` carries no TCP. vLLM over this package then needs another route between the hosts (the LAN) for both the rendezvous and the data: set the addresses accordingly (see the two-host guide).
