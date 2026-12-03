import os
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["MLX_BATCH_INVARIANT"] = "1"

import mlx.core as mx
from vllm import LLM, SamplingParams

TARGET = "Explain the difference between a process and a thread in an operating system, including memory sharing and context switching."

llm = LLM(
    model="mlx-community/Qwen3-0.6B-4bit",
    max_model_len=512,
    block_size=16,
    max_num_seqs=8,
    max_num_batched_tokens=128,
    enable_prefix_caching=True,
    gpu_memory_utilization=0.35,
)

sp = SamplingParams(max_tokens=32, temperature=0.0, logprobs=5)
base = llm.generate([TARGET], sp)[0].outputs[0]
print("BASE tokens:", base.token_ids[:10], repr(base.text[:80]))

for name, other in [
    ("short_15", "What is the capital of France and why is it famous?"),
    ("med_60", "Write a detailed paragraph about " + "operating system kernels and memory management " * 6),
    ("long_160", "Explain " + "very " * 160 + "briefly what a kernel is."),
    ("vlong_350", "Explain " + "very " * 350 + "briefly what a kernel is."),
]:
    outs = llm.generate([TARGET, other], sp)
    cand = outs[0].outputs[0]
    diffs = []
    for pos in range(min(len(base.logprobs), len(cand.logprobs))):
        b_lp = base.logprobs[pos]
        c_lp = cand.logprobs[pos]
        common = set(b_lp.keys()) & set(c_lp.keys())
        linf = max((abs(b_lp[t].logprob - c_lp[t].logprob) for t in common), default=0.0)
        if linf > 0.0 or base.token_ids[pos] != cand.token_ids[pos]:
            diffs.append((pos, linf, base.token_ids[pos], cand.token_ids[pos]))
    print(f"{name:10s}: identical={base.token_ids == cand.token_ids}, diff_positions={len(diffs)}, first_diffs={diffs[:5]}")
