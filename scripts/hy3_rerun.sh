#!/usr/bin/env bash
# Second pass: re-run the configs that failed in the main sweep.
#   B_fp8_tp2_256k     — capture the FULL root cause (main sweep only kept tail -100)
#   D_tq_mtp2_skip80   — add the MTP draft-layer mods (eh_proj + SharedHead), which the
#                        main sweep did not apply
# Same driver semantics; writes to the same results dir so aggregation picks them up.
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
ts(){ date +%H:%M:%S; }

denv(){ echo "-e VLLM_HOST_IP=$1 -e RAY_OVERRIDE_NODE_IP_ADDRESS=$1 -e RAY_NODE_IP_ADDRESS=$1 \
 -e NCCL_SOCKET_IFNAME=$CLUSTER_IF -e GLOO_SOCKET_IFNAME=$CLUSTER_IF \
 -e TP_SOCKET_IFNAME=$CLUSTER_IF -e UCX_NET_DEVICES=$CLUSTER_IF \
 -e MN_IF_NAME=$CLUSTER_IF -e OMPI_MCA_btl_tcp_if_include=$CLUSTER_IF \
 -e NCCL_IB_HCA=$NCCL_HCAS -e NCCL_IB_DISABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 \
 -e RAY_memory_monitor_refresh_ms=0 -e RAY_num_prestart_python_workers=0 \
 -e RAY_object_store_memory=1073741824 -e VLLM_SKIP_INIT_MEMORY_CHECK=1 \
 -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
 -e VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm"; }

teardown(){ docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  ssh -o BatchMode=yes "$WORKER_IP" "docker rm -f $CONTAINER" >/dev/null 2>&1 || true; sleep 5; }

mem_gate(){
  sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
  ssh -o BatchMode=yes "$WORKER_IP" "sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null 2>&1" || true
  for i in $(seq 1 60); do
    ha=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    wa=$(ssh -o BatchMode=yes "$WORKER_IP" "awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo")
    [ "$ha" -ge 95 ] && [ "$wa" -ge 95 ] && { echo "  memgate OK ${ha}G/${wa}G avail"; return 0; }
    sleep 10
  done; return 1; }

bringup(){ # $1=profile  $2=apply_mtp_mods(0/1)
  local pfile="$1" mtp="$2"
  teardown; mem_gate || return 1
  docker run -d --rm --name "$CONTAINER" --gpus all --network host --privileged --ipc host \
    $(denv "$HEAD_IP") -v "$MODEL":/models/Hy3-NVFP4 -v "$MODS":/mods:ro "$IMAGE" sleep infinity >/dev/null 2>&1 || return 1
  ssh -o BatchMode=yes "$WORKER_IP" "docker run -d --rm --name $CONTAINER --gpus all --network host --privileged --ipc host \
    $(denv "$WORKER_IP") -v $MODEL:/models/Hy3-NVFP4 -v $MODS:/mods:ro $IMAGE sleep infinity" >/dev/null 2>&1 || return 1

  for t in head worker; do
    if [ "$t" = head ]; then EX="docker exec -i $CONTAINER"; else EX="ssh -o BatchMode=yes $WORKER_IP docker exec -i $CONTAINER"; fi
    $EX bash < "$MODS/fix-hy3-expert-bias-fp32.sh" >/dev/null 2>&1 || echo "  WARN expert_bias $t"
    $EX python3 /mods/fix-marlin-repack-gc.py >/dev/null 2>&1 || { echo "  FATAL marlin gc $t"; return 1; }
    if [ "$mtp" = "1" ]; then
      $EX bash < "$MODS/fix-hy3-mtp-nvfp4-eh-proj.sh" 2>&1 | sed "s/^/  [$t] /"
      $EX python3 /mods/fix-hy3-mtp-shared-head.py 2>&1 | sed "s/^/  [$t] /"
    fi
  done

  docker exec -d "$CONTAINER" bash -c "ray start --block --head --port $RAY_PORT \
    --object-store-memory 1073741824 --num-cpus 2 --node-ip-address $HEAD_IP \
    --include-dashboard=false --disable-usage-stats >> /proc/1/fd/1 2>&1"
  sleep 10
  ssh -o BatchMode=yes "$WORKER_IP" "docker exec -d $CONTAINER bash -c 'ray start --block \
    --object-store-memory 1073741824 --num-cpus 2 --disable-usage-stats \
    --address=$HEAD_IP:$RAY_PORT --node-ip-address $WORKER_IP >> /proc/1/fd/1 2>&1'"
  for i in $(seq 1 24); do
    n=$(docker exec "$CONTAINER" ray status 2>/dev/null | grep -c "^ 1 node_" || true)
    [ "$n" -ge 2 ] && { echo "  ray: $n nodes"; break; }; sleep 5
  done
  docker cp "$pfile" "$CONTAINER":/workspace/serve-profile.sh >/dev/null 2>&1
  docker exec -d "$CONTAINER" bash -c "bash /workspace/serve-profile.sh > /proc/1/fd/1 2>&1"
  return 0; }

wait_api(){ for i in $(seq 1 100); do
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$API/v1/models" 2>/dev/null || true)
    [ "$code" = 200 ] && return 0
    docker ps --format '{{.Names}}' | grep -q "^$CONTAINER$" || return 1
    sleep 15; done; return 1; }

bench(){ HF_HOME="$BENCHY_HF" "$BENCHY" --base-url http://127.0.0.1:$API/v1 --model hy3 \
    --depth $DEPTHS --pp 512 --tg 256 --exact-tg --runs 2 --latency-mode generation \
    --format json --save-result "$OUT/$1.json" > "$OUT/$1.stdout.txt" 2>&1; }

warmup(){ for k in 1 2; do curl -s -m 900 http://127.0.0.1:$API/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"hy3","messages":[{"role":"system","content":"Respond in English."},{"role":"user","content":"Count from one to thirty."}],"max_tokens":160,"temperature":0}' \
    >/dev/null 2>&1 || true; done; }

echo "=== RERUN START $(date) ==="
# label | profile | mtp_mods
for cfg in "B_fp8_tp2_256k|0" "D_tq_mtp2_skip80|1"; do
  IFS='|' read -r label mtp <<< "$cfg"
  [ -s "$OUT/$label.json" ] && { echo "SKIP $label (done)"; continue; }
  echo "=== $(ts) DEPLOY $label (mtp_mods=$mtp) ==="
  if ! bringup "$PROF/$label.sh" "$mtp"; then
    echo "$(ts) BRINGUP FAILED $label"; continue
  fi
  if wait_api; then
    echo "$(ts) API up -> warmup"; warmup
    echo "$(ts) bench $label"; bench "$label"; echo "$(ts) done $label"
  else
    echo "$(ts) API FAILED $label — saving FULL logs"
    docker logs "$CONTAINER" > "$OUT/$label.FULL.head.log" 2>&1 || true
    ssh -o BatchMode=yes "$WORKER_IP" "docker logs $CONTAINER" > "$OUT/$label.FULL.worker.log" 2>&1 || true
    echo "--- root cause candidates ($label) ---"
    grep -iE "ValueError|NotImplementedError|KeyError|AssertionError|not supported|unsupported|larger than|cannot|Cannot" \
      "$OUT/$label.FULL.head.log" | grep -viE "ActorHandle|weakref|_ops.py|library.py|UnicodeDecode" | head -8
  fi
done
teardown
echo "=== RERUN DONE $(date) ==="
