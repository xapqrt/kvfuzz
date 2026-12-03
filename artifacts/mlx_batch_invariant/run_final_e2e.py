#!/usr/bin/env python3
"""Milestone M5: Final Stone-Cold End-to-End Verification (Tests 3A, 3B, 3C)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import httpx

BASE_URL = "http://127.0.0.1:18001"
MODEL = "mlx-community/Qwen3-0.6B-4bit"
OUT_PATH = Path(
    "/Users/xapqrt/.gemini/antigravity/scratch/kvfuzz/artifacts/mlx_batch_invariant/final_e2e_verify.json"
)

PYTHONPATH = (
    "/Users/xapqrt/.gemini/antigravity/scratch/vllm-metal-overlay:"
    "/Users/xapqrt/.gemini/antigravity/scratch/mlx-batch-invariant/python"
)

OP_002_PROMPT = (
    "seedpfx000_527 seedpfx001_253 seedpfx002_193 seedpfx003_967 "
    "seedpfx004_975 seedpfx005_916 seedpfx006_650 seedpfx007_751 "
    "seedpfx008_603 seedpfx009_687 seedpfx010_962 seedpfx011_473 "
    "seedpfx012_093 seedpfx013_322 seedpfx014_811 seedpfx015_219 s2016_208"
)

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


def assert_no_servers_running() -> None:
    res = subprocess.run(
        ["pgrep", "-fl", "llama-server|vllm"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and res.stdout.strip():
        raise RuntimeError(f"Found lingering server processes:\n{res.stdout}")


def wait_for_server(proc: subprocess.Popen[bytes], timeout_s: float = 180.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
            raise RuntimeError(f"vllm serve exited prematurely ({proc.returncode}):\n{out[-2000:]}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Server did not become healthy in time")


def start_server(extra_args: list[str]) -> subprocess.Popen[bytes]:
    assert_no_servers_running()
    env = {
        **os.environ,
        "PYTHONPATH": PYTHONPATH,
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
        *extra_args,
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        wait_for_server(proc)
    except Exception:
        stop_server(proc)
        raise
    return proc


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.stdout:
        proc.stdout.close()
    # Give OS a moment to reap any child processes
    for _ in range(10):
        res = subprocess.run(["pgrep", "-fl", "llama-server|vllm"], capture_output=True, text=True)
        if res.returncode != 0 or not res.stdout.strip():
            return
        time.sleep(0.5)
    assert_no_servers_running()


def compare_logprobs(base_lp: dict, cand_lp: dict) -> dict:
    tokens_base = base_lp["tokens"]
    tokens_cand = cand_lp["tokens"]
    top_base = base_lp["top_logprobs"]
    top_cand = cand_lp["top_logprobs"]
    n = min(len(tokens_base), len(tokens_cand))
    scored_positions = 0
    divergent = 0
    top1_flips = 0
    max_kl = 0.0
    max_linf = 0.0
    for i in range(n):
        if tokens_base[i] != tokens_cand[i]:
            top1_flips += 1
        raw_tb = top_base[i]
        raw_tc = top_cand[i]
        if raw_tb is None and raw_tc is None:
            if tokens_base[i] != tokens_cand[i]:
                divergent += 1
            continue
        scored_positions += 1
        tb = raw_tb or {}
        tc = raw_tc or {}
        common = set(tb.keys()) & set(tc.keys())
        linf = max((abs(tb[k] - tc[k]) for k in common), default=0.0)
        kl = 0.0
        for k in common:
            p = math.exp(tb[k])
            if p > 0:
                kl += p * (tb[k] - tc[k])
        kl = max(0.0, kl)
        if linf > 0.0 or tokens_base[i] != tokens_cand[i] or set(tb.keys()) != set(tc.keys()):
            divergent += 1
        max_linf = max(max_linf, linf)
        max_kl = max(max_kl, kl)
    return {
        "positions": scored_positions,
        "total_tokens": n,
        "divergent_positions": divergent,
        "top1_flips": top1_flips,
        "max_coarse_kl_lower_bound": max_kl,
        "max_linf": max_linf,
    }


async def send_completion(
    client: httpx.AsyncClient,
    prompt: str,
    *,
    echo: bool,
    max_tokens: int,
) -> dict:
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
        timeout=180.0,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]


async def run_single(prompt: str, *, echo: bool, max_tokens: int) -> dict:
    async with httpx.AsyncClient() as client:
        return await send_completion(client, prompt, echo=echo, max_tokens=max_tokens)


async def run_conc(conc: int, *, echo: bool, max_tokens: int) -> dict:
    prompts = [TARGET_PROMPT] + COMPANION_PROMPTS[: conc - 1]
    async with httpx.AsyncClient() as client:
        tasks = [send_completion(client, p, echo=echo, max_tokens=max_tokens) for p in prompts]
        results = await asyncio.gather(*tasks)
    return results[0]


def run_test_3a() -> dict:
    print("=== Running Test 3A (op_002, L=169) ===", flush=True)
    proc = start_server(["--max-model-len", "512", "--disable-prefix-caching"])
    try:
        unchunked = asyncio.run(run_single(OP_002_PROMPT, echo=True, max_tokens=1))
    finally:
        stop_server(proc)

    proc = start_server(
        [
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
    )
    try:
        chunked = asyncio.run(run_single(OP_002_PROMPT, echo=True, max_tokens=1))
    finally:
        stop_server(proc)

    cmp_res = compare_logprobs(unchunked["logprobs"], chunked["logprobs"])
    assert cmp_res["positions"] == 169, f"Expected 169 positions, got {cmp_res['positions']}"
    assert cmp_res["divergent_positions"] == 0, f"Test 3A diverged: {cmp_res}"
    assert cmp_res["max_coarse_kl_lower_bound"] == 0.0, f"Test 3A KL != 0: {cmp_res}"
    assert cmp_res["max_linf"] == 0.0, f"Test 3A Linf != 0: {cmp_res}"
    print(f"Test 3A PASS: {cmp_res}", flush=True)
    return {
        "prompt": "op_002",
        "unchunked_positions": len(unchunked["logprobs"]["tokens"]),
        "chunked_positions": len(chunked["logprobs"]["tokens"]),
        "unchunked_vs_chunked": cmp_res,
    }


def run_test_3b() -> dict:
    print("=== Running Test 3B (L=2150) ===", flush=True)
    prompt_2150 = subprocess.check_output(
        [
            "/opt/homebrew/Cellar/vllm-metal/0.34.0/libexec/bin/python3.12",
            "-c",
            (
                "from transformers import AutoTokenizer; "
                f"tok = AutoTokenizer.from_pretrained({MODEL!r}); "
                "raw = 'seedpfx000_527 seedpfx001_253 seedpfx002_193 seedpfx003_967 ' * 140; "
                "t = tok.encode(raw)[:2150]; "
                "assert len(t) == 2150; "
                "s = tok.decode(t); "
                "assert len(tok.encode(s)) == 2150; "
                "print(s, end='')"
            ),
        ],
        text=True,
    )

    proc = start_server(
        [
            "--max-model-len",
            "4096",
            "--disable-prefix-caching",
            "--max-num-batched-tokens",
            "4096",
        ]
    )
    try:
        unchunked_echo = asyncio.run(run_single(prompt_2150, echo=True, max_tokens=1))
        unchunked_dec = asyncio.run(run_single(prompt_2150, echo=False, max_tokens=32))
    finally:
        stop_server(proc)

    proc = start_server(["--max-model-len", "4096", "--disable-prefix-caching"])
    try:
        stock_echo = asyncio.run(run_single(prompt_2150, echo=True, max_tokens=1))
        stock_dec = asyncio.run(run_single(prompt_2150, echo=False, max_tokens=32))
    finally:
        stop_server(proc)

    echo_cmp = compare_logprobs(unchunked_echo["logprobs"], stock_echo["logprobs"])
    dec_cmp = compare_logprobs(unchunked_dec["logprobs"], stock_dec["logprobs"])
    same_tokens = (
        unchunked_dec["logprobs"]["tokens"] == stock_dec["logprobs"]["tokens"]
        and unchunked_dec["text"] == stock_dec["text"]
    )

    assert echo_cmp["positions"] == 2150, f"Expected 2150 prefill positions, got {echo_cmp}"
    assert echo_cmp["divergent_positions"] == 0, f"Test 3B prefill diverged: {echo_cmp}"
    assert echo_cmp["max_coarse_kl_lower_bound"] == 0.0
    assert echo_cmp["max_linf"] == 0.0

    assert dec_cmp["positions"] == 32, f"Expected 32 decode positions, got {dec_cmp}"
    assert dec_cmp["divergent_positions"] == 0, f"Test 3B decode diverged: {dec_cmp}"
    assert dec_cmp["max_coarse_kl_lower_bound"] == 0.0
    assert dec_cmp["max_linf"] == 0.0
    assert same_tokens, "Test 3B greedy tokens not identical"

    print(f"Test 3B PASS: prefill={echo_cmp}, decode={dec_cmp}", flush=True)
    return {
        "prompt_token_count": 2150,
        "echo_true_cmp": echo_cmp,
        "echo_false_cmp": dec_cmp,
        "greedy_tokens_identical": same_tokens,
    }


def run_test_3c() -> dict:
    print("=== Running Test 3C (conc = 1, 2, 4, 8) ===", flush=True)
    proc = start_server(
        [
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
    )
    try:
        base_echo = asyncio.run(run_conc(1, echo=True, max_tokens=1))
        base_dec = asyncio.run(run_conc(1, echo=False, max_tokens=32))
        results: dict = {
            "target_prompt_echo_positions": len(base_echo["logprobs"]["tokens"]),
            "target_gen_tokens_count": len(base_dec["logprobs"]["tokens"]),
            "baseline_gen_text": base_dec["text"],
            "comparisons_vs_conc_1": {},
        }
        for conc in (2, 4, 8):
            cand_echo = asyncio.run(run_conc(conc, echo=True, max_tokens=1))
            cand_dec = asyncio.run(run_conc(conc, echo=False, max_tokens=32))
            echo_cmp = compare_logprobs(base_echo["logprobs"], cand_echo["logprobs"])
            dec_cmp = compare_logprobs(base_dec["logprobs"], cand_dec["logprobs"])
            same_tokens = (
                base_dec["logprobs"]["tokens"] == cand_dec["logprobs"]["tokens"]
                and base_dec["text"] == cand_dec["text"]
            )
            assert echo_cmp["divergent_positions"] == 0, f"Test 3C conc={conc} prefill diverged: {echo_cmp}"
            assert echo_cmp["max_coarse_kl_lower_bound"] == 0.0
            assert echo_cmp["max_linf"] == 0.0
            assert dec_cmp["positions"] == 32
            assert dec_cmp["divergent_positions"] == 0, f"Test 3C conc={conc} decode diverged: {dec_cmp}"
            assert dec_cmp["max_coarse_kl_lower_bound"] == 0.0
            assert dec_cmp["max_linf"] == 0.0
            assert same_tokens, f"Test 3C conc={conc} greedy tokens not identical"
            results["comparisons_vs_conc_1"][f"conc_{conc}"] = {
                "echo_true_cmp": echo_cmp,
                "echo_false_cmp": dec_cmp,
                "greedy_tokens_identical": same_tokens,
            }
            print(f"Test 3C conc={conc} PASS: prefill={echo_cmp}, decode={dec_cmp}", flush=True)
    finally:
        stop_server(proc)
    return results


def check_homebrew_clean() -> dict:
    res = subprocess.run(
        [
            "find",
            "/opt/homebrew/Cellar/vllm-metal/0.34.0",
            "-newer",
            "/opt/homebrew/Cellar/vllm-metal/0.34.0/INSTALL_RECEIPT.json",
            "-not",
            "-path",
            "*/__pycache__/*",
            "-type",
            "f",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    newer_files = [line for line in res.stdout.strip().splitlines() if line]
    non_sbom = [f for f in newer_files if not f.endswith("/sbom.spdx.json")]
    assert not non_sbom, f"Modified Homebrew files found: {non_sbom}"
    return {
        "cellar_path": "/opt/homebrew/Cellar/vllm-metal/0.34.0",
        "newer_than_install_receipt": newer_files,
        "non_sbom_modifications": non_sbom,
        "clean": True,
    }


def main() -> int:
    assert_no_servers_running()
    hb_check = check_homebrew_clean()
    test_3a = run_test_3a()
    test_3b = run_test_3b()
    test_3c = run_test_3c()
    assert_no_servers_running()

    payload = {
        "model": MODEL,
        "pythonpath": PYTHONPATH,
        "env": {"VLLM_BATCH_INVARIANT": "1", "MLX_BATCH_INVARIANT": "1"},
        "homebrew_check": hb_check,
        "test_3a": test_3a,
        "test_3b": test_3b,
        "test_3c": test_3c,
        "all_passed": True,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved final verification to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
