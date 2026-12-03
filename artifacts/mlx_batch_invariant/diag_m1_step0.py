import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["MLX_BATCH_INVARIANT"] = "1"

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from vllm import LLM, SamplingParams
from vllm_metal.metal import get_ops

TARGET_PROMPT = "Explain the difference between a process and a thread in an operating system, including memory sharing."
OTHER_PROMPT = "Explain " + "very " * 160 + "briefly what a kernel is."

llm = LLM(
    model="mlx-community/Qwen3-0.6B-4bit",
    max_model_len=512,
    block_size=16,
    max_num_seqs=8,
    max_num_batched_tokens=128,
    enable_prefix_caching=True,
    gpu_memory_utilization=0.35,
)

runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
model = runner.model

logits_cap = {"conc1": [], "conc2": []}
pa_cap = {"conc1": [], "conc2": []}
current_mode = None

def to_np(x):
    mx.eval(x)
    return np.array(x.astype(mx.float32))

# Hook model.__call__ to capture logits at every step
orig_model_call = type(model).__call__
def hooked_model_call(self, *args, **kwargs):
    out = orig_model_call(self, *args, **kwargs)
    if current_mode is not None and self is model:
        expected = 1 if current_mode == "conc1" else 2
        if out.ndim == 2 and out.shape[0] == expected:
            logits_cap[current_mode].append(to_np(out)[0])
        elif out.ndim == 3 and out.shape[0] == 1 and out.shape[1] == expected:
            logits_cap[current_mode].append(to_np(out)[0, 0])
    return out
type(model).__call__ = hooked_model_call

ops = get_ops()
orig_pa = ops.paged_attention_primitive
def hooked_pa(query, *args, **kwargs):
    out = orig_pa(query, *args, **kwargs)
    if current_mode is not None:
        expected = 1 if current_mode == "conc1" else 2
        if query.shape[0] == expected:
            pa_cap[current_mode].append(to_np(out)[0])
    return out
ops.paged_attention_primitive = hooked_pa

sp = SamplingParams(max_tokens=32, temperature=0.0)

current_mode = "conc1"
out1 = llm.generate([TARGET_PROMPT], sp)
current_mode = None

current_mode = "conc2"
out2 = llm.generate([TARGET_PROMPT, OTHER_PROMPT], sp)
current_mode = None

t1 = out1[0].outputs[0].token_ids
t2 = out2[0].outputs[0].token_ids
print("conc1 tokens:", t1[:10], "len=", len(t1))
print("conc2 tokens:", t2[:10], "len=", len(t2))
print("tokens identical:", t1 == t2)

print(f"Captured logits steps: conc1={len(logits_cap['conc1'])}, conc2={len(logits_cap['conc2'])}")
for i in range(min(len(logits_cap["conc1"]), len(logits_cap["conc2"]))):
    d = np.max(np.abs(logits_cap["conc1"][i] - logits_cap["conc2"][i]))
    if d > 0.0 or i < 3:
        print(f"step {i:2d}: logits max_abs_diff={d:.6e}, tok1={t1[i] if i < len(t1) else None}, tok2={t2[i] if i < len(t2) else None}")

print(f"Captured PA calls: conc1={len(pa_cap['conc1'])}, conc2={len(pa_cap['conc2'])}")
for i in range(min(len(pa_cap["conc1"]), len(pa_cap["conc2"]))):
    d = np.max(np.abs(pa_cap["conc1"][i] - pa_cap["conc2"][i]))
    if d > 0.0:
        print(f"FIRST PA diff at call {i} (step {i//28} layer {i%28}): max_abs_diff={d:.6e}")
        break
