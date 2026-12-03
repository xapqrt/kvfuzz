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

def first_row(x):
    arr = to_np(x)
    if arr.ndim == 3 and arr.shape[0] == 1:
        return arr[0, 0]
    return arr[0]

def wrap_module(parent, attr_name, key_name, is_embed=False, capture_input=False):
    orig = getattr(parent, attr_name)
    class Hook(nn.Module):
        def __init__(self):
            super().__init__()
            object.__setattr__(self, "_orig", orig)
        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_orig"), name)
        def __call__(self, x, *args, **kwargs):
            global step_idx
            if is_embed and current_mode is not None:
                step_idx += 1
            orig_mod = object.__getattribute__(self, "_orig")
            out = orig_mod(x, *args, **kwargs)
            if current_mode is not None and step_idx == 1:
                if key_name not in captures[current_mode]:
                    if capture_input:
                        captures[current_mode][key_name + "_in"] = first_row(x)
                    captures[current_mode][key_name] = first_row(out)
            return out
    object.__setattr__(parent, attr_name, Hook())

wrap_module(model.model, "embed_tokens", "embed", is_embed=True)
layer0 = model.model.layers[0]
wrap_module(layer0, "input_layernorm", "l0_in_norm")
attn_wrap = layer0.self_attn
attn0 = next(v for v in attn_wrap.__dict__.values() if hasattr(v, "q_proj"))
for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
    wrap_module(attn0, name, f"l0_{name}")
for name in ("q_norm", "k_norm"):
    if hasattr(attn0, name):
        wrap_module(attn0, name, f"l0_{name}")
wrap_module(layer0, "post_attention_layernorm", "l0_post_norm", capture_input=True)
wrap_module(layer0, "mlp", "l0_mlp")
wrap_module(model.model, "norm", "final_norm")

# Hook prepare_sdpa_qkv
orig_prep = sdpa_mod.prepare_sdpa_qkv
def hooked_prep(*args, **kwargs):
    res = orig_prep(*args, **kwargs)
    q, k, v = res[0], res[1], res[2]
    if current_mode is not None and step_idx == 1:
        if "l0_q_rope" not in captures[current_mode]:
            captures[current_mode]["l0_q_rope"] = to_np(q)[0]
            captures[current_mode]["l0_k_rope"] = to_np(k)[0]
            captures[current_mode]["l0_v_prep"] = to_np(v)[0]
    return res
sdpa_mod.prepare_sdpa_qkv = hooked_prep

# Hook paged_attention_primitive on ops
ops = get_ops()
orig_pa = ops.paged_attention_primitive
pa_layer = 0
def hooked_pa(query, *args, **kwargs):
    global pa_layer
    out = orig_pa(query, *args, **kwargs)
    if current_mode is not None and step_idx == 1:
        captures[current_mode][f"pa_L{pa_layer}"] = to_np(out)[0]
        if pa_layer == 0:
            print(f"[{current_mode}] step 1 PA L0: q.shape={query.shape}, cu_seqlens_q={to_np(args[7]) if len(args)>7 else 'kw'}, kwargs={ {k:v for k,v in kwargs.items() if k in ('num_decode_requests','num_decode_tokens','max_decode_context_len','gqa_length_plan','nax_split_hint','nax_prefill_split_hint')} }")
        pa_layer += 1
    return out
ops.paged_attention_primitive = hooked_pa

# Hook model.__call__ for lm_head logits
orig_model_call = type(model).__call__
def hooked_model_call(self, *args, **kwargs):
    out = orig_model_call(self, *args, **kwargs)
    if current_mode is not None and self is model and step_idx == 1:
        captures[current_mode]["lm_head"] = first_row(out)
    return out
type(model).__call__ = hooked_model_call

sp = SamplingParams(max_tokens=2, temperature=0.0)

captures["conc1"] = {}
current_mode = "conc1"
step_idx = -1
pa_layer = 0
out1 = llm.generate([TARGET], sp)
current_mode = None

captures["conc2"] = {}
current_mode = "conc2"
step_idx = -1
pa_layer = 0
out2 = llm.generate([TARGET, OTHER], sp)
current_mode = None

print("\n=== PER-OP ACTIVATION DIFF (conc1 vs conc2, decode step 0 / step_idx=1) ===")
for k, a in captures["conc1"].items():
    b = captures["conc2"].get(k)
    if b is None:
        print(f"{k:22s}: MISSING in conc2")
        continue
    diff = np.max(np.abs(a - b))
    if diff > 0.0 or not k.startswith("pa_L") or k in ("pa_L0", "pa_L1", "pa_L27"):
        print(f"{k:22s}: shape={str(a.shape):15s} max_abs_diff={diff:.6e}")
