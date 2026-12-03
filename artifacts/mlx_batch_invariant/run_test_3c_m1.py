import asyncio
import json
import math
import subprocess
import sys
import time
import urllib.request

import httpx

BASE_URL = "http://127.0.0.1:18001"
MODEL = "mlx-community/Qwen3-0.6B-4bit"

TARGET_PROMPT = (
    "Explain the difference between a process and a thread in an operating system, "
    "including memory sharing and context switching."
)

COMPANION_PROMPTS = [
    "Explain " + "very " * 160 + "briefly what a kernel is.",
    "What is the capital of France and why is it famous for its architecture?",
    "Describe " + "carefully " * 140 + "how virtual memory paging works.",
    "Summarize the three laws of thermodynamics in one short paragraph.",
    "Explain " + "step by step " * 90 + "how TCP congestion control works.",
    "List five common sorting algorithms and their average time complexities.",
    "Describe " + "in detail " * 130 + "how B-trees are used in database indexing.",
]


def compare_logprobs(base_lp, cand_lp):
    tokens_base = base_lp["tokens"]
    tokens_cand = cand_lp["tokens"]
    top_base = base_lp["top_logprobs"]
    top_cand = cand_lp["top_logprobs"]
    n = min(len(tokens_base), len(tokens_cand))
    divergent = 0
    top1_flips = 0
    max_kl = 0.0
    max_linf = 0.0
    for i in range(n):
        if tokens_base[i] != tokens_cand[i]:
            top1_flips += 1
        tb = top_base[i] or {}
        tc = top_cand[i] or {}
        common = set(tb.keys()) & set(tc.keys())
        linf = max((abs(tb[k] - tc[k]) for k in common), default=0.0)
        kl = 0.0
        for k in common:
            p = math.exp(tb[k])
            if p > 0:
                kl += p * (tb[k] - tc[k])
        kl = max(0.0, kl)
        if linf > 0.0 or tokens_base[i] != tokens_cand[i]:
            divergent += 1
        max_linf = max(max_linf, linf)
        max_kl = max(max_kl, kl)
    return {
        "positions": n,
        "divergent_positions": divergent,
        "top1_flips": top1_flips,
        "max_coarse_kl_lower_bound": max_kl,
        "max_linf": max_linf,
    }


async def send_completion(client, prompt, *, echo: bool, max_tokens: int):
    resp = await client.post(
        f"{BASE_URL}/v1/completions",
        json={
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "logprobs": 5,
            "echo": echo,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]


async def run_conc(conc: int, *, echo: bool, max_tokens: int):
    prompts = [TARGET_PROMPT] + COMPANION_PROMPTS[: conc - 1]
    async with httpx.AsyncClient() as client:
        tasks = [send_completion(client, p, echo=echo, max_tokens=max_tokens) for p in prompts]
        results = await asyncio.gather(*tasks)
    return results[0]


def wait_for_server(timeout_s: float = 120.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Server did not become healthy in time")


def main():
    env = {
        **__import__("os").environ,
        "PYTHONPATH": "/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay:/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python",
        "VLLM_BATCH_INVARIANT": "1",
        "MLX_BATCH_INVARIANT": "1",
    }
    cmd = [
        "/opt/homebrew/bin/vllm",
        "serve",
        MODEL,
        "--port",
        "18001",
        "--gpu-memory-utilization",
        "0.35",
        "--max-model-len",
        "512",
        "--block-size",
        "16",
        "--max-num-seqs",
        "8",
        "--max-num-batched-tokens",
        "128",
        "--enable-prefix-caching",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        wait_for_server()
        results = {"comparisons_vs_conc_1": {}}
        base_echo = asyncio.run(run_conc(1, echo=True, max_tokens=1))
        base_dec = asyncio.run(run_conc(1, echo=False, max_tokens=32))
        results["target_prompt_echo_positions"] = len(base_echo["logprobs"]["tokens"])
        results["target_gen_tokens_count"] = len(base_dec["logprobs"]["tokens"])
        results["baseline_gen_text"] = base_dec["text"]

        for conc in (2, 4, 8):
            cand_echo = asyncio.run(run_conc(conc, echo=True, max_tokens=1))
            cand_dec = asyncio.run(run_conc(conc, echo=False, max_tokens=32))
            echo_cmp = compare_logprobs(base_echo["logprobs"], cand_echo["logprobs"])
            dec_cmp = compare_logprobs(base_dec["logprobs"], cand_dec["logprobs"])
            same_tokens = (
                base_dec["logprobs"]["tokens"] == cand_dec["logprobs"]["tokens"]
                and base_dec["text"] == cand_dec["text"]
            )
            results["comparisons_vs_conc_1"][f"conc_{conc}"] = {
                "echo_true_cmp": echo_cmp,
                "echo_false_cmp": dec_cmp,
                "greedy_tokens_identical": same_tokens,
            }
        out_path = "/Users/xapqrt/.gemini/antigravity/scratch/kvfuzz/artifacts/mlx_batch_invariant/m1_test_3c_verify.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(json.dumps(results, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    main()
