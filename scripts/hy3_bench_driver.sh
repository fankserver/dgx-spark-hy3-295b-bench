#!/usr/bin/env bash
# Hy3-295B NVFP4 on 2x DGX Spark (GB10) — llama-benchy config sweep.
# Mirrors dgx-spark-qwen3.5-122b-bench: 7 configs x 14 depths, one knob per config.
# Run on the HEAD node (.79). Serve flags live in per-config profile files to avoid
# shell-quoting the --speculative-config JSON.
set -uo pipefail

HEAD_IP=10.0.0.1
WORKER_IP=10.0.0.2
CLUSTER_IF=enp1s0f1np1
NCCL_HCAS=rocep1s0f1,roceP2p1s0f1
IMAGE=vllm-hy3:ray
MODEL=/home/factory/models/Hy3-NVFP4
CONTAINER=vllm_node
RAY_PORT=29501
API=8000
OUT=/home/factory/hy3-bench-results
PROF=/home/factory/hy3-profiles
BENCHY=/home/factory/benchy-venv/bin/llama-benchy
BENCHY_HF=/home/factory/benchy-hf
MODS=/home/factory/hy3-mods
DEPTHS="0 512 1024 2048 3072 4096 6144 8192 12288 16384 24576 32768 49152 65536"

mkdir -p "$OUT" "$BENCHY_HF" "$PROF"
ts(){ date +%H:%M:%S; }

denv(){ # $1 = node ip
  echo "-e VLLM_HOST_IP=$1 -e RAY_OVERRIDE_NODE_IP_ADDRESS=$1 -e RAY_NODE_IP_ADDRESS=$1 \
 -e NCCL_SOCKET_IFNAME=$CLUSTER_IF -e GLOO_SOCKET_IFNAME=$CLUSTER_IF \
 -e TP_SOCKET_IFNAME=$CLUSTER_IF -e UCX_NET_DEVICES=$CLUSTER_IF \
 -e MN_IF_NAME=$CLUSTER_IF -e OMPI_MCA_btl_tcp_if_include=$CLUSTER_IF \
 -e NCCL_IB_HCA=$NCCL_HCAS -e NCCL_IB_DISABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 \
 -e RAY_memory_monitor_refresh_ms=0 -e RAY_num_prestart_python_workers=0 \
 -e RAY_object_store_memory=1073741824 -e VLLM_SKIP_INIT_MEMORY_CHECK=1 \
 -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
 -e VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm"
}

teardown(){
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  ssh -o BatchMode=yes "$WORKER_IP" "docker rm -f $CONTAINER" >/dev/null 2>&1 || true
  sleep 5
}

# FINDINGS §6: unified-memory pressure halves throughput. Refuse to bench a dirty node.
# Also drop page cache: reading a 158G checkpoint leaves cache the CUDA unified allocator
# cannot reclaim, which is what OOM-killed the worker mid-load.
mem_gate(){
  sync
  echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
  ssh -o BatchMode=yes "$WORKER_IP" "sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null 2>&1" || true
  for i in $(seq 1 60); do
    h=$(free -g | awk 'NR==2{print $3}')
    w=$(ssh -o BatchMode=yes "$WORKER_IP" "free -g | awk 'NR==2{print \$3}'")
    ha=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    wa=$(ssh -o BatchMode=yes "$WORKER_IP" "awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo")
    if [ "$h" -lt 25 ] && [ "$w" -lt 25 ] && [ "$ha" -ge 95 ] && [ "$wa" -ge 95 ]; then
      echo "  memgate OK head=${h}G used/${ha}G avail  worker=${w}G used/${wa}G avail"
      return 0
    fi
    echo "  memgate waiting: head=${h}G/${ha}G avail worker=${w}G/${wa}G avail"; sleep 10
  done
  echo "  memgate TIMEOUT"; return 1
}

bringup(){ # $1=extra_env  $2=profile_file
  local xenv="$1" pfile="$2"
  teardown
  mem_gate || return 1
  docker run -d --rm --name "$CONTAINER" --gpus all --network host --privileged --ipc host \
    $(denv "$HEAD_IP") $xenv -v "$MODEL":/models/Hy3-NVFP4 -v "$MODS":/mods:ro "$IMAGE" sleep infinity >/dev/null 2>&1 || return 1
  ssh -o BatchMode=yes "$WORKER_IP" "docker run -d --rm --name $CONTAINER --gpus all --network host --privileged --ipc host \
    $(denv "$WORKER_IP") $xenv -v $MODEL:/models/Hy3-NVFP4 -v $MODS:/mods:ro $IMAGE sleep infinity" >/dev/null 2>&1 || return 1

  # expert_bias fp32 (vllm#47777) — part of joeynyc's baseline
  docker exec -i "$CONTAINER" bash < "$MODS/fix-hy3-expert-bias-fp32.sh" >/dev/null 2>&1 \
    || echo "  WARN: expert-bias mod no-op/failed on head"
  ssh -o BatchMode=yes "$WORKER_IP" "docker exec -i $CONTAINER bash" < "$MODS/fix-hy3-expert-bias-fp32.sh" >/dev/null 2>&1 \
    || echo "  WARN: expert-bias mod no-op/failed on worker"

  # Layering trick (drowzeys): NVFP4 marlin repack OOMs GB10 mid-load without it.
  # Fatal: a silent no-op here means every config OOMs identically.
  docker exec -i "$CONTAINER" python3 /mods/fix-marlin-repack-gc.py >/dev/null 2>&1 \
    || { echo "  FATAL: marlin repack gc mod failed on head"; return 1; }
  ssh -o BatchMode=yes "$WORKER_IP" "docker exec -i $CONTAINER python3 /mods/fix-marlin-repack-gc.py" >/dev/null 2>&1 \
    || { echo "  FATAL: marlin repack gc mod failed on worker"; return 1; }
  echo "  mods: expert_bias fp32 + marlin repack gc applied both nodes"

  docker exec -d "$CONTAINER" bash -c "ray start --block --head --port $RAY_PORT \
    --object-store-memory 1073741824 --num-cpus 2 --node-ip-address $HEAD_IP \
    --include-dashboard=false --disable-usage-stats >> /proc/1/fd/1 2>&1"
  sleep 10
  ssh -o BatchMode=yes "$WORKER_IP" "docker exec -d $CONTAINER bash -c 'ray start --block \
    --object-store-memory 1073741824 --num-cpus 2 --disable-usage-stats \
    --address=$HEAD_IP:$RAY_PORT --node-ip-address $WORKER_IP >> /proc/1/fd/1 2>&1'"
  local n=0
  for i in $(seq 1 24); do
    n=$(docker exec "$CONTAINER" ray status 2>/dev/null | grep -c "^ 1 node_" || true)
    [ "$n" -ge 2 ] && { echo "  ray: $n nodes"; break; }
    sleep 5
  done
  [ "$n" -ge 2 ] || { echo "  WARN: ray shows $n node(s), expected 2"; }

  docker cp "$pfile" "$CONTAINER":/workspace/serve-profile.sh >/dev/null 2>&1
  docker exec -d "$CONTAINER" bash -c "bash /workspace/serve-profile.sh > /proc/1/fd/1 2>&1"
  return 0
}

wait_api(){ # cold load ~10-15 min
  for i in $(seq 1 100); do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API/v1/models" 2>/dev/null || true)
    [ "$code" = 200 ] && return 0
    docker ps --format '{{.Names}}' | grep -q "^$CONTAINER$" || return 1
    sleep 15
  done; return 1; }

bench(){ HF_HOME="$BENCHY_HF" "$BENCHY" --base-url http://127.0.0.1:$API/v1 --model hy3 \
    --depth $DEPTHS --pp 512 --tg 256 --exact-tg --runs 2 --latency-mode generation \
    --format json --save-result "$OUT/$1.json" > "$OUT/$1.stdout.txt" 2>&1; }

warmup(){ # FINDINGS §9: first bench after cold load is ~4x slow. Burn it.
  for k in 1 2; do
    curl -s -m 900 http://127.0.0.1:$API/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"hy3","messages":[{"role":"system","content":"Respond in English."},{"role":"user","content":"Count from one to thirty."}],"max_tokens":160,"temperature":0}' \
      >/dev/null 2>&1 || true
  done; }

echo "=== SWEEP START $(date) ==="
for label in A_tq_tp2_256k B_fp8_tp2_256k C_tq_eager D_tq_mtp2_skip80 E_tq_pp2 F_tq_chunk16k H_tq_nccl_dualrail; do
  [ -s "$OUT/$label.json" ] && { echo "=== $(ts) SKIP $label (already done) ==="; continue; }
  xenv=""
  [ "$label" = H_tq_nccl_dualrail ] && xenv="-e NCCL_IB_QPS_PER_CONNECTION=2 -e NCCL_IB_SPLIT_DATA_ON_QPS=1"
  echo "=== $(ts) DEPLOY $label ==="
  if ! bringup "$xenv" "$PROF/$label.sh"; then
    echo "$(ts) BRINGUP FAILED $label"
    docker logs --tail 60 "$CONTAINER" > "$OUT/$label.deployfail.txt" 2>&1 || true
    continue
  fi
  if wait_api; then
    echo "$(ts) API up -> warmup"; warmup
    echo "$(ts) bench $label"; bench "$label"
    echo "$(ts) done $label"
  else
    echo "$(ts) API FAILED $label"
    docker logs --tail 100 "$CONTAINER" > "$OUT/$label.deployfail.txt" 2>&1 || true
    ssh -o BatchMode=yes "$WORKER_IP" "docker logs --tail 60 $CONTAINER" > "$OUT/$label.worker.deployfail.txt" 2>&1 || true
  fi
done
teardown
echo "=== SWEEP DONE $(date) ==="
