# HYV3SharedHead quant fix (drowzeys; vllm#47792 family): the MTP draft head's
# ParallelLMHead must not receive quant_config — the checkpoint stores it BF16.
# Non-fatal if absent (means upstream already fixed it).
import os
import vllm

p = os.path.join(os.path.dirname(vllm.__file__), "model_executor/models/hy_v3_mtp.py")
src = open(p).read()
i = src.find("class HYV3SharedHead")
if i == -1:
    print("SHARED_HEAD FIX: class not found")
    raise SystemExit(0)
j = src.find("\nclass ", i + 1)
blk = src[i:j]
if "quant_config=quant_config" in blk:
    open(p, "w").write(src[:i] + blk.replace("quant_config=quant_config", "quant_config=None") + src[j:])
    print("SHARED_HEAD FIX: applied")
else:
    print("SHARED_HEAD FIX: pattern absent (already fixed or layout changed)")
