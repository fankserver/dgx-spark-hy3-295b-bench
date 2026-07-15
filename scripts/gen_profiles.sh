#!/usr/bin/env bash
# Generate the 7 per-config vLLM serve profiles for the Hy3 sweep.
# Baseline A = joeynyc profiles/hy3-nvfp4-tp2-256k-tq.sh verbatim.
set -euo pipefail
PROF=${1:-/home/factory/hy3-profiles}
mkdir -p "$PROF"

common_head() {
cat <<'EOF'
#!/bin/bash
export VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_SKIP_INIT_MEMORY_CHECK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EOF
}

common_tail() {
cat <<'EOF'
    --block-size 64 \
    --port 8000 \
    --host 0.0.0.0 \
    --served-model-name hy3 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser hy_v3 \
    --reasoning-parser hy_v3 \
    --trust-remote-code \
    --distributed-executor-backend ray
EOF
}

# A — baseline: joeynyc default (256K, turboquant k8v4, TP2, CUDA graphs, seqs 2)
{ common_head; cat <<'EOF'
vllm serve /models/Hy3-NVFP4 \
    --max-model-len 262144 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.85 \
    --kv-cache-dtype turboquant_k8v4 \
    -tp 2 -pp 1 \
EOF
common_tail; } > "$PROF/A_tq_tp2_256k.sh"

# B — KV dtype: fp8_e4m3 instead of turboquant
{ common_head; cat <<'EOF'
vllm serve /models/Hy3-NVFP4 \
    --max-model-len 262144 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.85 \
    --kv-cache-dtype fp8_e4m3 \
    -tp 2 -pp 1 \
EOF
common_tail; } > "$PROF/B_fp8_tp2_256k.sh"

# C — CUDA graphs off (the tonyd2wild / drowzeys vs joeynyc dispute)
{ common_head; cat <<'EOF'
vllm serve /models/Hy3-NVFP4 \
    --max-model-len 262144 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.85 \
    --kv-cache-dtype turboquant_k8v4 \
    --enforce-eager \
    -tp 2 -pp 1 \
EOF
common_tail; } > "$PROF/C_tq_eager.sh"

# D — MTP k=2 + layer-80 KV exemption (drowzeys' unlock)
{ common_head; cat <<'EOF'
vllm serve /models/Hy3-NVFP4 \
    --max-model-len 262144 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.85 \
    --kv-cache-dtype turboquant_k8v4 \
    --kv-cache-dtype-skip-layers 80 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
    -tp 2 -pp 1 \
EOF
common_tail; } > "$PROF/D_tq_mtp2_skip80.sh"

# E — PP=2 instead of TP=2 (joeynyc: 16% slower)
{ common_head; cat <<'EOF'
vllm serve /models/Hy3-NVFP4 \
    --max-model-len 262144 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.85 \
    --kv-cache-dtype turboquant_k8v4 \
    -tp 1 -pp 2 \
EOF
common_tail; } > "$PROF/E_tq_pp2.sh"

# F — prefill chunk 16384 instead of 8192
{ common_head; cat <<'EOF'
vllm serve /models/Hy3-NVFP4 \
    --max-model-len 262144 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 16384 \
    --gpu-memory-utilization 0.85 \
    --kv-cache-dtype turboquant_k8v4 \
    -tp 2 -pp 1 \
EOF
common_tail; } > "$PROF/F_tq_chunk16k.sh"

# H — dual-rail NCCL QP spread (author left this commented out / untested)
{ common_head; cat <<'EOF'
export NCCL_IB_QPS_PER_CONNECTION=2
export NCCL_IB_SPLIT_DATA_ON_QPS=1
vllm serve /models/Hy3-NVFP4 \
    --max-model-len 262144 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.85 \
    --kv-cache-dtype turboquant_k8v4 \
    -tp 2 -pp 1 \
EOF
common_tail; } > "$PROF/H_tq_nccl_dualrail.sh"

chmod +x "$PROF"/*.sh
echo "profiles written to $PROF:"; ls -1 "$PROF"
