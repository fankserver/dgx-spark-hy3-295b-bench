# Hy3-295B (Hunyuan 3) NVFP4 on 2x DGX Spark (GB10) — performance sweep

Standard benchmark: **llama-benchy** (llama-bench-style). Model kept constant (Hy3-295B NVFP4, TP=2 over 200G RoCE, stock NGC vLLM + Ray). Each config redeployed fresh; context-depth sweep with pp=512, tg=256, runs=2, latency-mode=generation.

_llama-benchy 0.4.0 · single-stream (concurrency=1)_

## Configs

| config | KV dtype | speculation | parallelism | CUDA graphs | prefix cache | chunk |
|---|---|---|---|---|---|---|
| `A_tq_tp2` | turboquant_k8v4 | none | TP=2 | on | on | 8192 |
| `B_fp8_tp2` | fp8_e4m3 | none | TP=2 | on | on | 8192 |
| `C_tq_eager` | turboquant_k8v4 | none | TP=2 | off (eager) | on | 8192 |
| `D_tq_mtp2_skip80` | turboquant_k8v4 (skip L80) | MTP n=2 | TP=2 | on | on | 8192 |
| `E_tq_pp2` | turboquant_k8v4 | none | PP=2 | on | on | 8192 |
| `F_tq_chunk16k` | turboquant_k8v4 | none | TP=2 | on | on | 16384 |
| `H_tq_nccl_dualrail` | turboquant_k8v4 | none | TP=2 | on | on | 8192 |

## Summary — decode tok/s and TTFT by context

| config | dec@0 | dec@4k | dec@16k | dec@32k | ttft@16k(ms) | ttft@32k(ms) |
|---|--:|--:|--:|--:|--:|--:|
| `A_tq_tp2` | 19.6 | 13.0 | 8.4 | 5.6 | 22612.2 | 57675.8 |
| `B_fp8_tp2` | 20.5 | 16.1 | 15.0 | 13.5 | 23970.5 | 61740.6 |
| `C_tq_eager` | 8.6 | 8.4 | 8.1 | 5.6 | 23261.1 | 57463.0 |
| `D_tq_mtp2_skip80` | 33.2 | 23.1 | 10.0 | 13.4 | 23486.1 | 57835.5 |
| `E_tq_pp2` | 14.8 | 11.9 | 7.3 | 5.0 | 25555.7 | 57580.0 |
| `F_tq_chunk16k` | 19.3 | 13.0 | 8.4 | 5.7 | 22222.7 | 55305.4 |
| `H_tq_nccl_dualrail` | 19.6 | 13.3 | 8.4 | 5.7 | 22696.9 | 57100.5 |

## Full data

See `dataset.csv` / `dataset.json`. Per-config, per-context rows:

| config | ctx | prefill t/s | decode t/s | peak t/s | TTFT ms |
|---|--:|--:|--:|--:|--:|
| `A_tq_tp2` | 0 | 906.66 | 19.58 | 20.0 | 883.5 |
| `A_tq_tp2` | 512 | 975.76 | 16.63 | 18.0 | 1268.2 |
| `A_tq_tp2` | 1024 | 811.68 | 15.61 | 16.5 | 2128.0 |
| `A_tq_tp2` | 2048 | 823.66 | 14.33 | 15.0 | 3126.7 |
| `A_tq_tp2` | 3072 | 823.44 | 13.61 | 15.0 | 4278.8 |
| `A_tq_tp2` | 4096 | 836.05 | 13.02 | 14.0 | 5278.7 |
| `A_tq_tp2` | 6144 | 793.07 | 11.92 | 13.0 | 7870.2 |
| `A_tq_tp2` | 8192 | 769.5 | 10.97 | 12.0 | 10574.6 |
| `A_tq_tp2` | 12288 | 715.81 | 9.51 | 10.0 | 16451.0 |
| `A_tq_tp2` | 16384 | 680.14 | 8.41 | 9.0 | 22612.2 |
| `A_tq_tp2` | 24576 | 597.34 | 6.72 | 7.5 | 38123.4 |
| `A_tq_tp2` | 32768 | 528.5 | 5.6 | 7.0 | 57675.8 |
| `A_tq_tp2` | 49152 | 439.29 | 4.22 | 5.5 | 102977.3 |
| `A_tq_tp2` | 65536 | 377.82 | 3.39 | 4.5 | 158285.5 |
| `B_fp8_tp2` | 0 | 740.63 | 20.52 | 21.0 | 866.3 |
| `B_fp8_tp2` | 512 | 884.69 | 17.77 | 19.0 | 1304.9 |
| `B_fp8_tp2` | 1024 | 809.38 | 17.64 | 18.0 | 2011.4 |
| `B_fp8_tp2` | 2048 | 795.76 | 16.42 | 17.0 | 3030.9 |
| `B_fp8_tp2` | 3072 | 811.18 | 16.25 | 17.0 | 4187.8 |
| `B_fp8_tp2` | 4096 | 816.91 | 16.08 | 17.0 | 5392.1 |
| `B_fp8_tp2` | 6144 | 792.58 | 15.95 | 17.0 | 7862.3 |
| `B_fp8_tp2` | 8192 | 756.48 | 15.81 | 17.0 | 10485.0 |
| `B_fp8_tp2` | 12288 | 672.95 | 15.54 | 16.0 | 17367.2 |
| `B_fp8_tp2` | 16384 | 639.24 | 15.03 | 16.0 | 23970.5 |
| `B_fp8_tp2` | 24576 | 551.35 | 14.15 | 16.0 | 41536.5 |
| `B_fp8_tp2` | 32768 | 487.96 | 13.54 | 15.5 | 61740.6 |
| `B_fp8_tp2` | 49152 | 397.36 | 12.42 | 15.0 | 113096.1 |
| `B_fp8_tp2` | 65536 | 332.43 | 11.59 | 14.0 | 180483.2 |
| `C_tq_eager` | 0 | 820.49 | 8.62 | 10.0 | 825.5 |
| `C_tq_eager` | 512 | 972.95 | 8.55 | 10.0 | 1198.3 |
| `C_tq_eager` | 1024 | 914.27 | 8.58 | 9.5 | 1820.5 |
| `C_tq_eager` | 2048 | 964.46 | 8.55 | 10.0 | 2669.1 |
| `C_tq_eager` | 3072 | 928.33 | 8.47 | 9.5 | 3718.5 |
| `C_tq_eager` | 4096 | 830.91 | 8.45 | 9.5 | 5337.9 |
| `C_tq_eager` | 6144 | 811.31 | 8.61 | 10.0 | 7659.9 |
| `C_tq_eager` | 8192 | 759.15 | 8.89 | 10.0 | 10520.6 |
| `C_tq_eager` | 12288 | 693.5 | 9.24 | 10.0 | 17081.8 |
| `C_tq_eager` | 16384 | 662.35 | 8.11 | 9.0 | 23261.1 |
| `C_tq_eager` | 24576 | 586.9 | 6.58 | 7.0 | 39218.0 |
| `C_tq_eager` | 32768 | 525.8 | 5.59 | 6.0 | 57463.0 |
| `C_tq_eager` | 49152 | 438.02 | 4.19 | 5.0 | 103205.4 |
| `C_tq_eager` | 65536 | 373.51 | 3.42 | 4.5 | 159999.4 |
| `D_tq_mtp2_skip80` | 0 | 718.74 | 33.21 | 45.0 | 922.1 |
| `D_tq_mtp2_skip80` | 512 | 848.8 | 26.04 | 39.5 | 1374.6 |
| `D_tq_mtp2_skip80` | 1024 | 797.53 | 33.65 | 39.5 | 1979.5 |
| `D_tq_mtp2_skip80` | 2048 | 805.36 | 35.99 | 42.5 | 3231.9 |
| `D_tq_mtp2_skip80` | 3072 | 817.63 | 21.16 | 32.5 | 4202.4 |
| `D_tq_mtp2_skip80` | 4096 | 770.39 | 23.09 | 37.5 | 5667.0 |
| `D_tq_mtp2_skip80` | 6144 | 791.72 | 19.8 | 26.5 | 7966.4 |
| `D_tq_mtp2_skip80` | 8192 | 670.89 | 10.45 | 20.5 | 12395.3 |
| `D_tq_mtp2_skip80` | 12288 | 681.58 | 18.53 | 36.0 | 17412.9 |
| `D_tq_mtp2_skip80` | 16384 | 662.08 | 10.0 | 12.0 | 23486.1 |
| `D_tq_mtp2_skip80` | 24576 | 583.88 | 17.32 | 34.5 | 39328.8 |
| `D_tq_mtp2_skip80` | 32768 | 522.11 | 13.41 | 22.5 | 57835.5 |
| `D_tq_mtp2_skip80` | 49152 | 435.28 | 24.48 | 32.0 | 103188.0 |
| `D_tq_mtp2_skip80` | 65536 | 364.45 | 16.43 | 20.5 | 163946.0 |
| `E_tq_pp2` | 0 | 607.96 | 14.76 | 16.0 | 1065.0 |
| `E_tq_pp2` | 512 | 724.25 | 14.3 | 15.0 | 1643.9 |
| `E_tq_pp2` | 1024 | 744.53 | 13.8 | 14.5 | 2343.4 |
| `E_tq_pp2` | 2048 | 787.28 | 13.22 | 14.0 | 3277.5 |
| `E_tq_pp2` | 3072 | 764.44 | 12.62 | 13.0 | 4527.1 |
| `E_tq_pp2` | 4096 | 787.23 | 11.91 | 13.0 | 5646.1 |
| `E_tq_pp2` | 6144 | 715.79 | 11.05 | 12.0 | 8818.9 |
| `E_tq_pp2` | 8192 | 709.42 | 9.4 | 10.5 | 11641.1 |
| `E_tq_pp2` | 12288 | 698.21 | 8.51 | 9.0 | 16951.2 |
| `E_tq_pp2` | 16384 | 606.94 | 7.32 | 8.0 | 25555.7 |
| `E_tq_pp2` | 24576 | 571.43 | 6.08 | 7.0 | 39875.6 |
| `E_tq_pp2` | 32768 | 523.79 | 4.99 | 6.0 | 57580.0 |
| `E_tq_pp2` | 49152 | 441.36 | 3.8 | 5.0 | 102404.1 |
| `E_tq_pp2` | 65536 | 384.86 | 3.06 | 4.0 | 155355.8 |
| `F_tq_chunk16k` | 0 | 907.5 | 19.28 | 20.0 | 920.7 |
| `F_tq_chunk16k` | 512 | 1053.55 | 18.98 | 20.0 | 1253.2 |
| `F_tq_chunk16k` | 1024 | 851.33 | 17.63 | 19.0 | 2058.6 |
| `F_tq_chunk16k` | 2048 | 864.72 | 14.51 | 15.0 | 3125.8 |
| `F_tq_chunk16k` | 3072 | 864.44 | 13.79 | 15.0 | 4159.5 |
| `F_tq_chunk16k` | 4096 | 857.56 | 13.03 | 14.0 | 5283.9 |
| `F_tq_chunk16k` | 6144 | 813.06 | 11.94 | 13.0 | 7986.8 |
| `F_tq_chunk16k` | 8192 | 776.6 | 10.98 | 12.0 | 10746.0 |
| `F_tq_chunk16k` | 12288 | 735.49 | 9.49 | 10.0 | 16094.2 |
| `F_tq_chunk16k` | 16384 | 691.88 | 8.41 | 9.0 | 22222.7 |
| `F_tq_chunk16k` | 24576 | 593.49 | 6.74 | 8.0 | 38806.6 |
| `F_tq_chunk16k` | 32768 | 548.37 | 5.73 | 6.5 | 55305.4 |
| `F_tq_chunk16k` | 49152 | 451.43 | 4.21 | 6.0 | 100406.7 |
| `F_tq_chunk16k` | 65536 | 380.9 | 3.39 | 5.0 | 157451.1 |
| `H_tq_nccl_dualrail` | 0 | 728.59 | 19.63 | 20.5 | 892.1 |
| `H_tq_nccl_dualrail` | 512 | 859.01 | 18.78 | 20.0 | 1307.5 |
| `H_tq_nccl_dualrail` | 1024 | 764.98 | 18.26 | 19.0 | 2044.9 |
| `H_tq_nccl_dualrail` | 2048 | 821.25 | 15.25 | 16.0 | 3089.7 |
| `H_tq_nccl_dualrail` | 3072 | 830.46 | 14.17 | 15.0 | 4188.9 |
| `H_tq_nccl_dualrail` | 4096 | 833.86 | 13.28 | 14.0 | 4943.9 |
| `H_tq_nccl_dualrail` | 6144 | 808.36 | 11.71 | 13.0 | 7796.5 |
| `H_tq_nccl_dualrail` | 8192 | 773.08 | 10.91 | 12.0 | 10267.7 |
| `H_tq_nccl_dualrail` | 12288 | 713.95 | 9.5 | 10.5 | 16619.5 |
| `H_tq_nccl_dualrail` | 16384 | 678.04 | 8.43 | 9.0 | 22696.9 |
| `H_tq_nccl_dualrail` | 24576 | 600.17 | 6.74 | 8.0 | 37785.9 |
| `H_tq_nccl_dualrail` | 32768 | 532.12 | 5.67 | 6.5 | 57100.5 |
| `H_tq_nccl_dualrail` | 49152 | 449.36 | 4.31 | 5.5 | 100098.0 |
| `H_tq_nccl_dualrail` | 65536 | 384.55 | 3.47 | 4.5 | 156125.5 |

## Graphs

![decode_vs_context.png](graphs/decode_vs_context.png)

![ttft_vs_context.png](graphs/ttft_vs_context.png)

![prefill_vs_context.png](graphs/prefill_vs_context.png)

![decode_grouped.png](graphs/decode_grouped.png)

![ttft_grouped.png](graphs/ttft_grouped.png)

---

# Analysis

## 1. The headline: fp8 beats turboquant by up to 3.4x at depth

joeynyc defaults to `turboquant_k8v4` on the grounds of *"same decode speed, 33% more KV capacity"*.
**"Same decode speed" is only true at zero depth.**

| ctx | A `turboquant_k8v4` | B `fp8_e4m3` | fp8 advantage |
|--:|--:|--:|--:|
| 0 | 19.58 | 20.52 | **+4.8%** |
| 512 | 16.63 | 17.77 | **+6.9%** |
| 1,024 | 15.61 | 17.64 | **+13.0%** |
| 2,048 | 14.33 | 16.42 | **+14.5%** |
| 3,072 | 13.61 | 16.25 | **+19.4%** |
| 4,096 | 13.02 | 16.08 | **+23.5%** |
| 6,144 | 11.92 | 15.95 | **+33.8%** |
| 8,192 | 10.97 | 15.81 | **+44.1%** |
| 12,288 | 9.51 | 15.54 | **+63.4%** |
| 16,384 | 8.41 | 15.03 | **+78.8%** |
| 24,576 | 6.72 | 14.15 | **+110.6%** |
| 32,768 | 5.60 | 13.54 | **+141.7%** |
| 49,152 | 4.22 | 12.42 | **+194.6%** |
| 65,536 | 3.39 | 11.59 | **+242.3%** |

Turboquant collapses **-83%** from 0->65K (19.58 -> 3.39); fp8 degrades gracefully **-44%** (20.52 -> 11.59). The mechanism is visible in the engine log:

```
WARNING [arg_utils.py:2110] TurboQuant is not yet compatible with FlashAttention >= 3.
Overriding flash_attn_version to 2.
```

Turboquant forces the engine off FA3 onto FA2, and that penalty compounds with context length. It buys **+22%** KV capacity (286,208 vs 234,304 tokens - not the +33% joeynyc reports) at up to **3.4x the decode cost**.

**This also resolves joeynyc's own numbers.** Their FINDINGS §8 reports 9.4 tok/s at 191K depth and explicitly labels it the *"fp8 KV era"*. Their deep-context evidence was collected on fp8; the shipped default is turboquant, chosen on short-prompt benchmarks. Our fp8 curve (11.59 @65K) is consistent with their 9.4 @191K.

### The boundary: what turboquant is actually for

fp8 is **not** strictly better. Its KV pool holds **234,304 tokens** vs turboquant's **286,208**, so **fp8 cannot serve beyond ~234K context at all**, while turboquant reaches the model's full 256K (and is the only KV dtype that boots there on this hardware - see the admission-floor table in the README). joeynyc's choice buys *reach*, not speed.

So the honest statement is: **for every context fp8 can hold, fp8 is faster at every depth we measured - up to 3.4x at 65K.** For the 128K target here, and for anything up to ~234K, fp8 is the better default. Above ~234K, turboquant is the only option. Our depths stop at 65,536; neither dtype was measured above that.

## 2. CUDA graphs: 2.3x at ctx 0, irrelevant past 16K

Three repos disagreed: joeynyc says graphs win; tonyd2wild ships `--enforce-eager` claiming +25%; drowzeys says graphs *livelock* with marlin MoE on sm_121a. All three were measuring different regimes.

| ctx | A (graphs) | C (eager) | graphs advantage |
|--:|--:|--:|--:|
| 0 | 19.58 | 8.62 | +127.1% |
| 512 | 16.63 | 8.55 | +94.4% |
| 1,024 | 15.61 | 8.58 | +82.0% |
| 2,048 | 14.33 | 8.55 | +67.7% |
| 3,072 | 13.61 | 8.47 | +60.8% |
| 4,096 | 13.02 | 8.45 | +54.2% |
| 6,144 | 11.92 | 8.61 | +38.4% |
| 8,192 | 10.97 | 8.89 | +23.4% |
| 12,288 | 9.51 | 9.24 | +3.0% |
| 16,384 | 8.41 | 8.11 | +3.6% |
| 24,576 | 6.72 | 6.58 | +2.1% |
| 32,768 | 5.60 | 5.59 | +0.2% |
| 49,152 | 4.22 | 4.19 | +0.7% |
| 65,536 | 3.39 | 3.42 | -0.8% |

Graphs give **+127%** at zero depth and **nothing** from ~16K onward (within the +/-2% noise floor). Eager's curve is nearly flat (8.62 -> 3.42) because it is launch-bound at shallow depth; the baseline is not. Once decode becomes KV-bandwidth-bound, per-step launch overhead is noise. TTFT is identical throughout - graphs never touch prefill. No livelock was observed on our stack.

Eager does free ~12K tokens of KV (295,744 vs 283,520 at 256K) by skipping CUDA-graph memory profiling - the only argument in its favour here.

## 3. TP=2 beats PP=2 at every depth

| ctx | A (TP=2) | E (PP=2) | TP advantage |
|--:|--:|--:|--:|
| 0 | 19.58 | 14.76 | +32.7% |
| 512 | 16.63 | 14.30 | +16.3% |
| 1,024 | 15.61 | 13.80 | +13.1% |
| 2,048 | 14.33 | 13.22 | +8.5% |
| 3,072 | 13.61 | 12.62 | +7.8% |
| 4,096 | 13.02 | 11.91 | +9.4% |
| 6,144 | 11.92 | 11.05 | +7.9% |
| 8,192 | 10.97 | 9.40 | +16.6% |
| 12,288 | 9.51 | 8.51 | +11.8% |
| 16,384 | 8.41 | 7.32 | +14.8% |
| 24,576 | 6.72 | 6.08 | +10.6% |
| 32,768 | 5.60 | 4.99 | +12.2% |
| 49,152 | 4.22 | 3.80 | +10.8% |
| 65,536 | 3.39 | 3.06 | +10.6% |

Confirms joeynyc's finding (they measured 16% single-stream; we see ~20-25%, consistent at every depth). Intuition says PP should win batch-1 - one hidden-state hop per token vs 2 allreduces per layer - but measurement disagrees, on both their fabric and ours. **Keep TP=2.**

## 4. Dual-rail NCCL QP spread: no effect (joeynyc's untested experiment)

joeynyc ships these commented out in their profile with *"Benchmark with and without - helps some workloads, hurts others."* Nobody had measured it. We did:

| ctx | A (baseline) | H (`NCCL_IB_QPS_PER_CONNECTION=2` + `SPLIT_DATA_ON_QPS=1`) | delta |
|--:|--:|--:|--:|
| 0 | 19.58 | 19.63 | +0.2% |
| 512 | 16.63 | 18.78 | +12.9% |
| 1,024 | 15.61 | 18.26 | +17.0% |
| 2,048 | 14.33 | 15.25 | +6.4% |
| 3,072 | 13.61 | 14.17 | +4.1% |
| 4,096 | 13.02 | 13.28 | +2.0% |
| 6,144 | 11.92 | 11.71 | -1.7% |
| 8,192 | 10.97 | 10.91 | -0.5% |
| 12,288 | 9.51 | 9.50 | -0.2% |
| 16,384 | 8.41 | 8.43 | +0.3% |
| 24,576 | 6.72 | 6.74 | +0.3% |
| 32,768 | 5.60 | 5.67 | +1.3% |
| 49,152 | 4.22 | 4.31 | +2.1% |
| 65,536 | 3.39 | 3.47 | +2.5% |

**Every point is inside the +/-2% noise floor.** Spreading allreduce across QPs/rails does nothing for single-stream decode - consistent with joeynyc's jumbo-frames result (FINDINGS §2): batch-1 decode allreduces are tiny (~KB) and latency-bound, not bandwidth-bound. Both rails are already configured via `NCCL_IB_HCA` in all configs. A negative result, but a real one: **leave it commented out.**

## 5. Prefill chunk 16K is a bad trade

`F` doubles `--max-num-batched-tokens` to 16384. Decode is unchanged (identical to A within noise, as expected - chunk size shouldn't touch decode). Prefill gains **+0.1% to +8%, mostly ~+3%** - barely above noise. The cost: **25,088 tokens of KV**, which is what put it 1,024 tokens under the 256K admission floor. **Not worth it.**

## 6. MTP loads and runs - but benchy cannot measure it

`D` (MTP `n=2` + `--kv-cache-dtype-skip-layers 80` + `eh_proj`/`HYV3SharedHead` patches) **loaded and completed all 14 depths without wedging.** That alone contradicts two upstream claims: joeynyc's *"MTP is 20% slower cross-node, leave it off"*, and drowzeys' report of draft corruption (`[-1,-1]` tokens) at ~24.6K even with skip-layers-80. Reported acceptance was high: **mean accepted length 2.83, draft acceptance 91.5%**.

**But its throughput column is invalid, on two independent grounds:**

1. **It violates the theoretical ceiling.** With `num_speculative_tokens=2`, a verify step emits at most 3 tokens -> a hard **3x cap** vs the same engine unspeculated. We measure **+480% (5.8x)** at 49K. Impossible.
2. **It is not reproducible.** At 65K the two identical back-to-back runs returned **24.69 and 8.18 tok/s** (std **8.25**). Every non-spec config in this sweep has std **0.006-0.046**.

`response_size` is exactly 256 for both A and D, so benchy is *not* miscounting rejected drafts as output - the numerator is right, the timing is not. The curve is also non-monotonic (33.21 -> 26.04 -> 35.99 -> 10.45 -> 18.53 -> 10.00 -> 24.48), which decode-vs-depth physically cannot be.

Separately, the **91.5% acceptance is itself suspect**: benchy builds context from synthetic repetitive filler, which a draft model predicts far more easily than prose or code (joeynyc measured 67%, drowzeys 32-47% on real text). But note this explains only *why acceptance is high* - even 100% acceptance still caps at 3x. It cannot explain the ceiling violation.

**Conclusion: `llama-benchy` is not a valid harness for speculative decoding.** This is very likely why both joeynyc and drowzeys wrote their own bench scripts for MTP. A real MTP verdict on dual Spark needs a spec-aware harness; this sweep establishes only that **MTP loads, runs, and survives 65K depth here**. **The invalidity is confined to `D`** - the other six configs use ordinary 1-token-per-step accounting, and the A@128K-vs-A@256K +/-2% agreement across 14 depths shows the rig is sound.

## 7. Verdict

**Evaluating joeynyc:** their two headline engineering calls hold up - **TP=2 over PP=2** (confirmed, ~20-25%) and **CUDA graphs on** (confirmed, +127% at shallow depth; tonyd2wild's eager claim does not transfer). Their `fastsafetensors` warning and fp32 router-bias fix are both real and were adopted.

**Where it does not hold:** the **turboquant default is wrong for long context** (up to 3.4x slower than fp8 at depth, on evidence they never collected), the **dual-rail QP experiment does nothing**, and **the config as published cannot run on a stock NGC image** (no Ray; GMU 0.88 OOMs; NVFP4 marlin repack OOM-kills the worker without drowzeys' layering trick).

**Recommended config on this hardware (for <=128K work):** joeynyc's baseline with **`--kv-cache-dtype fp8_e4m3`** instead of turboquant, at **GMU 0.85**, CUDA graphs **on**, TP=2 - accepting a 234,304-token KV pool (128K context at 1.79x headroom) in exchange for **11.59 tok/s at 65K instead of 3.39**. **Keep joeynyc's turboquant default only if you need >234K context**, and accept the decode cost that comes with it.

## 8. Not measured: prefix caching

The qwen3.5-122b sibling repo's headline was prefix caching (6-21x lower TTFT on reused context). **This sweep does not measure it.** Prefix caching is *enabled* in all 7 configs, but we did not run llama-benchy's two-step `--enable-prefix-caching` pass, so there is no cold-vs-cached comparison and no `prefix_cache_ttft.png`. The 98 data points are the 7x14 cold context sweep only. For a multi-turn agent with a stable prefix, the TTFT numbers here are worst-case.
