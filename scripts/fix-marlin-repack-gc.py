# "Layering trick" (from drowzeys' Hy3 repo): NVFP4 marlin repack balloons unified memory
# on GB10 and OOMs the node mid-load. Free per-layer repack scratch after each MoE layer.
# Exits non-zero if no anchor matches, so the caller can abort instead of OOMing 7 times.
import os, sys
import vllm

SITE = os.path.dirname(vllm.__file__)
TAIL = ("\n        # layering trick: free per-layer repack scratch (GB10 unified mem)\n"
        "        import gc\n"
        "        gc.collect()\n"
        "        torch.cuda.empty_cache()")

TARGETS = [
    (f"{SITE}/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a4_nvfp4.py",
     ["        self.moe_kernel.fused_experts.process_weights_after_loading(layer)",
      "            routing_tables=layer._expert_routing_tables(),\n        )"]),
    (f"{SITE}/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe.py",
     ["        self.moe_kernel.fused_experts.process_weights_after_loading(layer)",
      "            routing_tables=layer._expert_routing_tables(),\n        )"]),
    (f"{SITE}/model_executor/layers/quantization/modelopt.py",
     ["        self._setup_kernel(\n            layer, w13, w2, w13_scale, w2_scale, w13_input_scale, w2_input_scale\n        )"]),
]

applied = False
for p, anchors in TARGETS:
    if not os.path.exists(p):
        print(f"  skip (absent): {p.rsplit('/',1)[-1]}")
        continue
    src = open(p).read()
    if "layering trick" in src:
        print(f"  already applied: {p.rsplit('/',1)[-1]}")
        applied = True
        continue
    for a in anchors:
        if a in src:
            open(p, "w").write(src.replace(a, a + TAIL, 1))
            print(f"  APPLIED in {p.rsplit('/',1)[-1]} at anchor: {a.strip()[:60]}")
            applied = True
            break
    else:
        print(f"  anchor not found in {p.rsplit('/',1)[-1]}")

if not applied:
    print("FATAL: layering trick could not be applied — repack balloon unmitigated")
    sys.exit(1)
print("layering trick: OK")
