#!/usr/bin/env python3
"""Append the written analysis to the auto-generated comparison.md.
Run after aggregate_hy3.py (which regenerates comparison.md from scratch)."""
import json, glob, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "."
D = {}
for f in glob.glob(os.path.join(root, 'results/*.json')):
    lab = os.path.basename(f)[:-5]
    D[lab] = {b['context_size']: b for b in json.load(open(f))['benchmarks']}
def dec(l, c): return D[l][c]['tg_throughput']['mean']
ctxs = sorted(D['A_tq_tp2'])

md = ["\n---\n\n# Analysis\n",
"## 1. The headline: fp8 beats turboquant by up to 3.4x at depth\n",
"joeynyc defaults to `turboquant_k8v4` on the grounds of *\"same decode speed, 33% more KV capacity\"*.",
"**\"Same decode speed\" is only true at zero depth.**\n",
"| ctx | A `turboquant_k8v4` | B `fp8_e4m3` | fp8 advantage |", "|--:|--:|--:|--:|"]
for c in ctxs:
    a, b = dec('A_tq_tp2', c), dec('B_fp8_tp2', c)
    md.append(f"| {c:,} | {a:.2f} | {b:.2f} | **{(b-a)/a*100:+.1f}%** |")
md += ["", "Turboquant collapses **-83%** from 0->65K (19.58 -> 3.39); fp8 degrades gracefully **-44%** "
"(20.52 -> 11.59). The mechanism is visible in the engine log:\n",
"```\nWARNING [arg_utils.py:2110] TurboQuant is not yet compatible with FlashAttention >= 3.\n"
"Overriding flash_attn_version to 2.\n```\n",
"Turboquant forces the engine off FA3 onto FA2, and that penalty compounds with context length. "
"It buys **+22%** KV capacity (286,208 vs 234,304 tokens - not the +33% joeynyc reports) at up to "
"**3.4x the decode cost**.\n",
"**This also resolves joeynyc's own numbers.** Their FINDINGS §8 reports 9.4 tok/s at 191K depth and "
"explicitly labels it the *\"fp8 KV era\"*. Their deep-context evidence was collected on fp8; the "
"shipped default is turboquant, chosen on short-prompt benchmarks. Our fp8 curve (11.59 @65K) is "
"consistent with their 9.4 @191K.\n",
"### The boundary: what turboquant is actually for\n",
"fp8 is **not** strictly better. Its KV pool holds **234,304 tokens** vs turboquant's **286,208**, so "
"**fp8 cannot serve beyond ~234K context at all**, while turboquant reaches the model's full 256K "
"(and is the only KV dtype that boots there on this hardware - see the admission-floor table in the "
"README). joeynyc's choice buys *reach*, not speed.\n",
"So the honest statement is: **for every context fp8 can hold, fp8 is faster at every depth we "
"measured - up to 3.4x at 65K.** For the 128K target here, and for anything up to ~234K, fp8 is the "
"better default. Above ~234K, turboquant is the only option. Our depths stop at 65,536; neither dtype "
"was measured above that.\n",
"## 2. CUDA graphs: 2.3x at ctx 0, irrelevant past 16K\n",
"Three repos disagreed: joeynyc says graphs win; tonyd2wild ships `--enforce-eager` claiming +25%; "
"drowzeys says graphs *livelock* with marlin MoE on sm_121a. All three were measuring different regimes.\n",
"| ctx | A (graphs) | C (eager) | graphs advantage |", "|--:|--:|--:|--:|"]
for c in ctxs:
    a, cc = dec('A_tq_tp2', c), dec('C_tq_eager', c)
    md.append(f"| {c:,} | {a:.2f} | {cc:.2f} | {(a-cc)/cc*100:+.1f}% |")
md += ["", "Graphs give **+127%** at zero depth and **nothing** from ~16K onward (within the +/-2% noise "
"floor). Eager's curve is nearly flat (8.62 -> 3.42) because it is launch-bound at shallow depth; the "
"baseline is not. Once decode becomes KV-bandwidth-bound, per-step launch overhead is noise. "
"TTFT is identical throughout - graphs never touch prefill. No livelock was observed on our stack.\n",
"Eager does free ~12K tokens of KV (295,744 vs 283,520 at 256K) by skipping CUDA-graph memory "
"profiling - the only argument in its favour here.\n",
"## 3. TP=2 beats PP=2 at every depth\n",
"| ctx | A (TP=2) | E (PP=2) | TP advantage |", "|--:|--:|--:|--:|"]
for c in ctxs:
    a, e = dec('A_tq_tp2', c), dec('E_tq_pp2', c)
    md.append(f"| {c:,} | {a:.2f} | {e:.2f} | {(a-e)/e*100:+.1f}% |")
md += ["", "Confirms joeynyc's finding (they measured 16% single-stream; we see ~20-25%, consistent at "
"every depth). Intuition says PP should win batch-1 - one hidden-state hop per token vs 2 allreduces "
"per layer - but measurement disagrees, on both their fabric and ours. **Keep TP=2.**\n",
"## 4. Dual-rail NCCL QP spread: no effect (joeynyc's untested experiment)\n",
"joeynyc ships these commented out in their profile with *\"Benchmark with and without - helps some "
"workloads, hurts others.\"* Nobody had measured it. We did:\n",
"| ctx | A (baseline) | H (`NCCL_IB_QPS_PER_CONNECTION=2` + `SPLIT_DATA_ON_QPS=1`) | delta |", "|--:|--:|--:|--:|"]
for c in ctxs:
    a, h = dec('A_tq_tp2', c), dec('H_tq_nccl_dualrail', c)
    md.append(f"| {c:,} | {a:.2f} | {h:.2f} | {(h-a)/a*100:+.1f}% |")
md += ["", "**Every point is inside the +/-2% noise floor.** Spreading allreduce across QPs/rails does nothing "
"for single-stream decode - consistent with joeynyc's jumbo-frames result (FINDINGS §2): batch-1 decode "
"allreduces are tiny (~KB) and latency-bound, not bandwidth-bound. Both rails are already configured via "
"`NCCL_IB_HCA` in all configs. A negative result, but a real one: **leave it commented out.**\n",
"## 5. Prefill chunk 16K is a bad trade\n",
"`F` doubles `--max-num-batched-tokens` to 16384. Decode is unchanged (identical to A within noise, as "
"expected - chunk size shouldn't touch decode). Prefill gains **+0.1% to +8%, mostly ~+3%** - barely above "
"noise. The cost: **25,088 tokens of KV**, which is what put it 1,024 tokens under the 256K admission floor. "
"**Not worth it.**\n",
"## 6. MTP loads and runs - but benchy cannot measure it\n",
"`D` (MTP `n=2` + `--kv-cache-dtype-skip-layers 80` + `eh_proj`/`HYV3SharedHead` patches) **loaded and "
"completed all 14 depths without wedging.** That alone contradicts two upstream claims: joeynyc's "
"*\"MTP is 20% slower cross-node, leave it off\"*, and drowzeys' report of draft corruption "
"(`[-1,-1]` tokens) at ~24.6K even with skip-layers-80. Reported acceptance was high: **mean accepted "
"length 2.83, draft acceptance 91.5%**.\n",
"**But its throughput column is invalid, on two independent grounds:**\n",
"1. **It violates the theoretical ceiling.** With `num_speculative_tokens=2`, a verify step emits at most "
"3 tokens -> a hard **3x cap** vs the same engine unspeculated. We measure **+480% (5.8x)** at 49K. Impossible.",
"2. **It is not reproducible.** At 65K the two identical back-to-back runs returned **24.69 and 8.18 tok/s** "
"(std **8.25**). Every non-spec config in this sweep has std **0.006-0.046**.\n",
"`response_size` is exactly 256 for both A and D, so benchy is *not* miscounting rejected drafts as output - "
"the numerator is right, the timing is not. The curve is also non-monotonic (33.21 -> 26.04 -> 35.99 -> 10.45 -> "
"18.53 -> 10.00 -> 24.48), which decode-vs-depth physically cannot be.\n",
"Separately, the **91.5% acceptance is itself suspect**: benchy builds context from synthetic repetitive "
"filler, which a draft model predicts far more easily than prose or code (joeynyc measured 67%, drowzeys "
"32-47% on real text). But note this explains only *why acceptance is high* - even 100% acceptance still "
"caps at 3x. It cannot explain the ceiling violation.\n",
"**Conclusion: `llama-benchy` is not a valid harness for speculative decoding.** This is very likely why "
"both joeynyc and drowzeys wrote their own bench scripts for MTP. A real MTP verdict on dual Spark needs a "
"spec-aware harness; this sweep establishes only that **MTP loads, runs, and survives 65K depth here**. "
"**The invalidity is confined to `D`** - the other six configs use ordinary 1-token-per-step accounting, and "
"the A@128K-vs-A@256K +/-2% agreement across 14 depths shows the rig is sound.\n",
"## 7. Verdict\n",
"**Evaluating joeynyc:** their two headline engineering calls hold up - **TP=2 over PP=2** (confirmed, "
"~20-25%) and **CUDA graphs on** (confirmed, +127% at shallow depth; tonyd2wild's eager claim does not "
"transfer). Their `fastsafetensors` warning and fp32 router-bias fix are both real and were adopted.\n",
"**Where it does not hold:** the **turboquant default is wrong for long context** (up to 3.4x slower than "
"fp8 at depth, on evidence they never collected), the **dual-rail QP experiment does nothing**, and **the "
"config as published cannot run on a stock NGC image** (no Ray; GMU 0.88 OOMs; NVFP4 marlin repack OOM-kills "
"the worker without drowzeys' layering trick).\n",
"**Recommended config on this hardware (for <=128K work):** joeynyc's baseline with "
"**`--kv-cache-dtype fp8_e4m3`** instead of turboquant, at **GMU 0.85**, CUDA graphs **on**, TP=2 - "
"accepting a 234,304-token KV pool (128K context at 1.79x headroom) in exchange for **11.59 tok/s at 65K "
"instead of 3.39**. **Keep joeynyc's turboquant default only if you need >234K context**, and accept the "
"decode cost that comes with it.\n",
"## 8. Not measured: prefix caching\n",
"The qwen3.5-122b sibling repo's headline was prefix caching (6-21x lower TTFT on reused context). "
"**This sweep does not measure it.** Prefix caching is *enabled* in all 7 configs, but we did not run "
"llama-benchy's two-step `--enable-prefix-caching` pass, so there is no cold-vs-cached comparison and no "
"`prefix_cache_ttft.png`. The 98 data points are the 7x14 cold context sweep only. For a multi-turn agent "
"with a stable prefix, the TTFT numbers here are worst-case.\n"]
open(os.path.join(root, 'comparison.md'), 'a').write("\n".join(md))
print("appended analysis")
