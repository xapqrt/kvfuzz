import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["MLX_BATCH_INVARIANT"] = "1"

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from vllm import LLM, SamplingParams
import vllm_metal.attention.impls.sdpa as sdpa_mod
from vllm_metal.metal import get_ops

TARGET = "Explain the difference between a process and a thread in an operating system, including memory sharing and context switching."
OTHER = "Explain " + "very " * 160 + "briefly what a kernel is."

llm = LLM(
    model="mlx-community/Qwen3-0.6B-4bit",
    max_model_len=512,
    block_size=16,
    max_num_seqs=8,
    max_num_batched_tokens=128,
    enable_prefix_caching=False,
    gpu_memory_utilization=0.35,
)

runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
model = runner.model

captures = {}
current_mode = None
step_idx = -1

def to_np(x):
    mx.eval(x)
    return np.array(x.astype(mx.float32))

orig_embed = type(model.model.embed_tokens).__call__
def hooked_embed(self, *args, **kwargs):
    global step_idx
    if self is model.model.embed_tokens and current_mode is not None:
        step_idx += 1
    return orig_embed(self, *args, **kwargs)
type(model.model.embed_tokens).__call__ = hooked_embed

ops = get_ops()
orig_pa = ops.paged_attention_primitive
pa_layer = 0
def hooked_pa(query, key_cache, value_cache, *args, **kwargs):
    global pa_layer
    out = orig_pa(query, key_cache, value_cache, *args, **kwargs)
    if current_mode is not None and step_idx == 1 and pa_layer == 1:
        captures[current_mode]["pa_L1_q"] = to_np(query)[0]
        captures[current_mode]["pa_L1_out"] = to_np(out)[0]
    if current_mode is not None and step_idx == 1:
        pa_layer += 1
    return out
ops.paged_attention_primitive = hooked_pa

sp = SamplingParams(max_tokens=2, temperature=0.0)

captures["conc1"] = {}
current_mode = "conc1"
step_idx = -1
pa_layer = 0
llm.generate([TARGET], sp)
current_mode = None

captures["conc2"] = {}
current_mode = "conc2"
step_idx = -1
pa_layer = 0
llm.generate([TARGET, OTHER], sp)
current_mode = None

for k in ("pa_L1_q", "pa_L1_out"):
    d = np.max(np.abs(captures["conc1"][k] - captures["conc2"][k]))
    print(f"{k:12s}: max_abs_diff={d:.6e}")
