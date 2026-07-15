# DGX Spark (GB10 ×2) — Hy3-295B (Hunyuan 3) NVFP4 performance benchmarks

Single-stream inference benchmarks for **Tencent Hy3-295B** (295B MoE / 21B active) served with
**vLLM + Ray at TP=2 across two DGX Sparks** over a 200 GbE RoCE fabric. Measured with the
standard **[llama-benchy](https://github.com/eugr/llama-benchy)** tool so numbers are comparable
to other Spark reports. Sweeps 7 engine configs × 14 context depths.

This is an independent evaluation of **[joeynyc/Hy3-295B-NVFP4-2x-DGX-Spark](https://github.com/joeynyc/Hy3-295B-NVFP4-2x-DGX-Spark)**
on a **stock NGC image**, cross-referenced against
**[drowzeys](https://github.com/drowzeys/keys-vLLm-0.25.0-Optimized-Tencent-Hy3-299B-NVFP4-MTP2-TurboQuant-KV-256K-2x-DGX-Spark)**
and **[tonyd2wild](https://github.com/tonyd2wild/Hy3-295B-NVFP4-MTP-2x-DGX-Spark)**.

**Headline:** the upstream default (`turboquant_k8v4` KV) **costs up to 3.4× decode speed for context
you probably aren't using**. It matches fp8 at zero depth and then collapses — by 65K, **fp8 is 3.4×
faster** (11.59 vs 3.39 tok/s) — because turboquant forces the engine off FlashAttention 3 onto FA2,
a penalty that compounds with depth. joeynyc's own deep-context number (9.4 tok/s @191K) is labelled
in their FINDINGS §8 as the *"fp8 KV era"*: **their shipped default was never deep-context
benchmarked**.

**The boundary matters, and it is what turboquant is actually for.** fp8's KV pool holds **234,304
tokens** vs turboquant's **286,208** — so fp8 simply *cannot serve beyond ~234K context*, while
turboquant reaches the model's full 256K. Below that ceiling, fp8 wins at every depth we measured.
So: **fp8 is the better default for ≤128K work (and anything ≤~234K); turboquant is only justified
if you genuinely need >234K reach**, and it is the only KV dtype that boots at 256K on this hardware.
Our depths stop at 65K — we have not measured either dtype above that. See
[`comparison.md`](comparison.md) for the full analysis.

## Environment

| | |
|---|---|
| **Model** | `0xSero/Hy3-299B-NVFP4` — Tencent Hy3 (Hunyuan 3), 295B MoE / 21B active, `HYV3ForCausalLM`, 80 layers, 192 experts / 8 active, hidden 4096, 64 attn heads / 8 KV heads, `max_position_embeddings` 262144 |
| **Quantization** | **NVFP4A16** (compressed-tensors, weight-only). 158 GB checkpoint → **78.22 GiB/node** at TP=2 |
| **Nodes** | 2× NVIDIA **GB10** (DGX Spark class), SM 12.1, 121 GiB unified LPDDR5X each |
| **Interconnect** | Direct ConnectX-7 **200 GbE RoCE**, dual-rail, MTU 9000, fw `28.45.4028 (NVD0000000087)`. Validated 195.54 Gb/s aggregate |
| **Serving engine** | vLLM **`0.22.1+7b9cb5b7.dev`** (NGC `26.06`), Ray 2.56.0, NCCL 2.30.5, torch 2.13.0a0 |
| **Container image** | `nvcr.io/nvidia/vllm:26.06-py3` + Ray (see `scripts/Dockerfile.hy3`) |
| **Driver / CUDA** | 580.159.03 / CUDA 13.0 (container runs CUDA 13.3 fwd-compat) |
| **OS / kernel** | Ubuntu 24.04.4 LTS, kernel `6.17.0-1026-nvidia`, aarch64 (Grace) |
| **Benchmark tool** | `llama-benchy` 0.4.0 |
| **Serving params (fixed)** | `--max-model-len 131072 --max-num-seqs 2 --gpu-memory-utilization 0.85 --block-size 64`, prefix caching on, Ray executor |
| **Benchmark params** | `--pp 512 --tg 256 --exact-tg --runs 2 --latency-mode generation`, depths `0 512 1024 2048 3072 4096 6144 8192 12288 16384 24576 32768 49152 65536` |
| **Date** | 2026-07-15 |

## Configs tested

Same model and checkpoint throughout; each config changes **one knob** from the `A` baseline.
`A` is joeynyc's default profile, adapted to the stock image (see *Deviations* below).

| config | KV dtype | speculation | parallelism | CUDA graphs | chunk | isolates |
|---|---|---|---|---|---|---|
| `A_tq_tp2` | turboquant_k8v4 | none | TP=2 | on | 8192 | baseline (joeynyc default) |
| `B_fp8_tp2` | **fp8_e4m3** | none | TP=2 | on | 8192 | KV dtype |
| `C_tq_eager` | turboquant_k8v4 | none | TP=2 | **off** | 8192 | CUDA graphs |
| `D_tq_mtp2_skip80` | turboquant_k8v4 (skip L80) | **MTP n=2** | TP=2 | on | 8192 | speculative decoding |
| `E_tq_pp2` | turboquant_k8v4 | none | **PP=2** | on | 8192 | TP vs PP |
| `F_tq_chunk16k` | turboquant_k8v4 | none | TP=2 | on | **16384** | prefill chunk size |
| `H_tq_nccl_dualrail` | turboquant_k8v4 | none | TP=2 | on | 8192 | dual-rail NCCL QP spread |

> **`D`'s throughput column is metric-invalid — do not compare it.** MTP loads and completes all 14
> depths (a result in itself), but `llama-benchy` cannot measure speculative decoding: its numbers
> exceed the hard 3× ceiling for `n=2` (+480% at 49K) and are not reproducible between identical
> runs (std 8.25 at 65K, vs 0.006–0.046 for every non-spec config). The invalidity is confined to
> `D`. See [`comparison.md`](comparison.md).

## Key results

| finding | evidence |
|---|---|
| **fp8 ≫ turboquant at depth — up to ~234K context** | 3.39 → **11.59** tok/s @65K (**+242%**). Contradicts joeynyc's "same decode speed". But fp8's pool caps at 234,304 tokens, so turboquant is still required above that. |
| **CUDA graphs: 2.3× at ctx 0, nothing past 16K** | A 19.58 vs C 8.62 @0; 8.41 vs 8.11 @16K. Both camps were right about different regimes. |
| **TP=2 > PP=2 everywhere** | ~20–25% (14.76 vs 19.58 @0). Confirms joeynyc (they measured 16%). |
| **Dual-rail NCCL QP spread does nothing** | H vs A within ±2% at every depth. joeynyc left this untested; now measured. |
| **chunk16k is a bad trade** | +3% prefill for −25,088 tokens KV. |
| **256K serves, but only just** | Baseline KV pool 283,520 vs a 262,144 floor = **1.08× headroom**. |

## The KV admission floor (why 128K)

vLLM refuses to boot if the KV pool cannot hold one full-length request. At `max-model-len 262144`
the baseline has only 8% headroom, so **any knob that costs KV cannot boot at 256K**:

| config | KV pool @0.85 | vs 262,144 (256K) | vs 131,072 (128K) |
|---|--:|:--|:--|
| `A` turboquant | 286,208 | ✅ 1.08× | ✅ 2.18× |
| `B` fp8 | 234,304 | ❌ −27,840 | ✅ 1.79× |
| `F` chunk16k | 261,120 | ❌ **−1,024** | ✅ 1.99× |
| `D` mtp2 | 261,760 | — | ✅ 2.00× |

`max_model_len` is an **admission cap, not an allocation** — halving it frees no memory and changes
no throughput. Verified: A@128K vs A@256K agree within **±2.7%** across all 14 depths (see
`results-256k/`). That also establishes the **±2% run-to-run noise floor** used to read every result
above. The canonical sweep runs at 128K so all 7 configs can be measured; the 256K run is kept in
[`results-256k/`](results-256k/) as a secondary finding.

## Deviations from joeynyc (required by the stock image)

joeynyc's README notes the NGC image is *"not the image our benchmarks used"* — they ran a
from-source vLLM 0.22.1-dev. The stock image needs three changes, each of which is a finding:

1. **Ray is not in the NGC image.** `--distributed-executor-backend ray` cannot work as written; we
   bake it in (`scripts/Dockerfile.hy3`).
2. **NVFP4 marlin repack OOM-kills the worker mid-load.** Fixed with drowzeys' "layering trick"
   (per-layer `gc.collect()` + `empty_cache()`); their pre-0.25 anchor applies cleanly to 0.22.1
   (`scripts/fix-marlin-repack-gc.py`).
3. **joeynyc's GMU 0.88 OOMs the stock image.** We use **0.85** (drowzeys' documented GB10 house
   rule), held constant across all 7 configs so knob isolation holds.

MTP additionally needs `--kv-cache-dtype-skip-layers 80` (drowzeys) plus the `eh_proj` and
`HYV3SharedHead` draft-layer patches. Note drowzeys reports MTP corrupting at ~24.6K even with
skip-layers-80; **that did not reproduce here** — D completed all 14 depths cleanly.

## Contents

- [`comparison.md`](comparison.md) — verdict, per-config analysis, tables, graphs
- [`dataset.csv`](dataset.csv) / [`dataset.json`](dataset.json) — every datapoint (7 configs × 14 depths = **98**)
- `graphs/` — decode/TTFT/prefill vs context, grouped bars. `decode_vs_context_no_mtp.png` excludes `D` (whose invalid spikes compress the axis) and is the clearest view of the fp8-vs-turboquant result
- `results/` — raw `llama-benchy` JSON per config + sweep log
- `results-256k/` — the 256K run (A/C/E only; B/D/F could not boot — see above)
- `scripts/` — driver, profile generator, aggregation, and the three in-container mods

## Reproduce

```bash
# 1. weights on BOTH nodes at the same path
hf download 0xSero/Hy3-299B-NVFP4 --local-dir ~/models/Hy3-NVFP4 --exclude "assets/*"
# 2. image with Ray on BOTH nodes
docker build -f scripts/Dockerfile.hy3 -t vllm-hy3:ray .
# 3. benchmark tool on the head
python3 -m venv ~/benchy-venv && ~/benchy-venv/bin/pip install -U llama-benchy
# 4. generate the 7 serve profiles, then run the sweep (redeploys per config)
bash scripts/gen_profiles.sh ~/hy3-profiles
bash scripts/hy3_bench_driver.sh
# 5. aggregate -> CSV/JSON/markdown/graphs
python3 scripts/aggregate_hy3.py results .
```

## Caveats

**Context depths are gpt2-approximate, not exact Hy3 tokens.** `llama-benchy` resolves its tokenizer
from the `--model` name against HuggingFace; ours is the local `--served-model-name hy3`, so it logs
`Falling back to 'gpt2' tokenizer as approximation` and builds each context with gpt2 tokenization.
The depth axis is therefore nominal. This applies **identically to all 7 configs**, so every
comparison here is unaffected — only the absolute depth labels are approximate.

Single-stream (concurrency=1), `--max-num-seqs 2`; `runs=2`, so ±2% run-to-run noise (measured).
Numbers are specific to this exact image/checkpoint/hardware/date, and **are not directly comparable
to joeynyc's** — they ran a from-source build at GMU 0.88; we run stock NGC at 0.85. drowzeys
independently measured this same image at ~22–23 tok/s short-context, consistent with our 19.6–20.5.
The checkpoint is a quant of `tencent/Hy3-preview`, not the final release. `D`'s throughput is
metric-invalid (above). Deep-context decode here is bandwidth-bound; prefill falls 907 → 378 tok/s
from 0 → 65K.
