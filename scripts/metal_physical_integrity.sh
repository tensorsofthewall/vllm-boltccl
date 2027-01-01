#!/bin/bash
. "$(dirname "$0")/_hosts.sh"; : "${MAC_DIR:?set MAC_DIR (the adapter checkout on the Mac)}"
# the CUDA+Metal vLLM 0.30 work physical byte-integrity: CUDA (Linux) <-> Metal (Mac) over Thunderbolt, both rank orders.  metal_physical_integrity.sh <A|B> [iters]
#   A: CUDA is PP rank 0 (the Linux host is the init host)   B: Metal is PP rank 0 (the Mac is the init host)
O=$1; IT=${2:-20}; cd "$(dirname "$0")/.."; PORT=$((29900 + RANDOM % 90)); mkdir -p results
if [ $O = A ]; then CR=0; MR=1; INIT=$LINUX_IP; else CR=1; MR=0; INIT=$MAC_IP; fi
bash scripts/aer_snapshot.sh | sed "s/^/before $O: /"
ssh -o BatchMode=yes $MAC_HOST "export PATH=/opt/homebrew/bin:\$PATH; cd $MAC_DIR && VLLM_BOLTCCL_ENABLE=1 VLLM_BOLTCCL_BACKEND=metal VLLM_BOLTCCL_ARCHITECTURE=Qwen3ForCausalLM VLLM_USE_V2_MODEL_RUNNER=0 VLLM_METAL_BUILD_FROM_SOURCE=1 VLLM_HOST_IP=$MAC_IP BOLTCCL_LOCAL_ENDPOINT=$MAC_IP:0 perl -e 'alarm 600; exec @ARGV' .venv-vllm030-metal/bin/python examples/metal_integrity_probe.py --role metal --rank $MR --init tcp://$INIT:$PORT --iters $IT --out results/metal_phys_$O" > results/metal_phys_${O}_mac.log 2>&1 &
env VLLM_BOLTCCL_ENABLE=1 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_HOST_IP=$LINUX_IP BOLTCCL_LOCAL_ENDPOINT=$LINUX_IP:0 timeout 600 .venv-vllm030-cuda/bin/python examples/metal_integrity_probe.py --role cuda --rank $CR --init tcp://$INIT:$PORT --iters $IT --out results/metal_phys_$O > results/metal_phys_${O}_linux.log 2>&1
echo "linux rc=$?"; wait
grep -h "RESULT\| ok\|MISMATCH" results/metal_phys_${O}_linux.log results/metal_phys_${O}_mac.log | grep -v "^objc" | cut -c1-330
bash scripts/aer_snapshot.sh | sed "s/^/after $O: /"
