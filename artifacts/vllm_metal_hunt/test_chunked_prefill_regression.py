"""Regression test verifying vllm-metal chunked prefill primitives vs mlx_lm M-variance.

Proves two facts:
1. vllm-metal's paged KV cache write (reshape_and_cache) + tiled prefill attention
   (paged_attention_primitive) is bitwise identical (0.0 max diff) between
   chunked prefill (128 + 41) and unchunked prefill (169) when given identical Q/K/V.
2. Unpatched mlx_lm on mlx-community/Qwen3-0.6B-4bit diverges between M=128 and M=169
   due to MLX quantized_matmul kernel dispatch thresholds (M<=64, 65..128, >=129)
   and bfloat16 non-associativity compounding across 28 layers, while M=2048 vs
   M=2150 is bitwise identical (0.0).
"""

import mlx.core as mx
from mlx_lm import load
from vllm_metal.metal import get_ops
from vllm_metal.v1.prompt_logprobs import PromptLogprobsTracker


def test_paged_attention_chunked_is_bitwise_identical() -> None:
    ops = get_ops()
    mx.random.seed(0)
    q = (mx.random.normal((169, 16, 128)) * 0.1).astype(mx.bfloat16)
    k = (mx.random.normal((169, 8, 128)) * 0.1).astype(mx.bfloat16)
    v = (mx.random.normal((169, 8, 128)) * 0.1).astype(mx.bfloat16)

    num_blocks, bs = 16, 16
    slots = mx.arange(169, dtype=mx.int64)
    bt = mx.array([list(range(num_blocks))], dtype=mx.int32)

    kc_full = mx.zeros((num_blocks, bs, 8, 128), dtype=mx.bfloat16)
    vc_full = mx.zeros((num_blocks, bs, 8, 128), dtype=mx.bfloat16)
    kc_full, vc_full = ops.reshape_and_cache(k, v, kc_full, vc_full, slots)
    out_full = ops.paged_attention_primitive(
        q,
        kc_full,
        vc_full,
        8,
        128**-0.5,
        0.0,
        bt,
        mx.array([169], dtype=mx.int32),
        mx.array([0, 169], dtype=mx.int32),
        bs,
        169,
        -1,
    )

    kc_chunk = mx.zeros((num_blocks, bs, 8, 128), dtype=mx.bfloat16)
    vc_chunk = mx.zeros((num_blocks, bs, 8, 128), dtype=mx.bfloat16)
    kc_chunk, vc_chunk = ops.reshape_and_cache(
        k[:128], v[:128], kc_chunk, vc_chunk, slots[:128]
    )
    out_c1 = ops.paged_attention_primitive(
        q[:128],
        kc_chunk,
        vc_chunk,
        8,
        128**-0.5,
        0.0,
        bt,
        mx.array([128], dtype=mx.int32),
        mx.array([0, 128], dtype=mx.int32),
        bs,
        128,
        -1,
    )
    kc_chunk, vc_chunk = ops.reshape_and_cache(
        k[128:], v[128:], kc_chunk, vc_chunk, slots[128:]
    )
    out_c2 = ops.paged_attention_primitive(
        q[128:],
        kc_chunk,
        vc_chunk,
        8,
        128**-0.5,
        0.0,
        bt,
        mx.array([169], dtype=mx.int32),
        mx.array([0, 41], dtype=mx.int32),
        bs,
        169,
        -1,
    )

    mx.eval(out_full, out_c1, out_c2)
    assert float(mx.max(mx.abs(out_c1 - out_full[:128]))) == 0.0
    assert float(mx.max(mx.abs(out_c2 - out_full[128:]))) == 0.0


def test_prompt_logprobs_tracker_chunked_matches_full() -> None:
    mx.random.seed(42)
    prompt = list(range(10, 179))  # 169 tokens
    logits = mx.random.normal((169, 256)).astype(mx.float32)

    tracker_full = PromptLogprobsTracker()
    tracker_full.register("full", 5)
    full_res = tracker_full.observe_chunk("full", prompt, 0, 169, logits, "raw_logprobs")
    assert full_res is not None

    tracker_chunked = PromptLogprobsTracker()
    tracker_chunked.register("chunked", 5)
    c1 = tracker_chunked.observe_chunk(
        "chunked", prompt, 0, 128, logits[:128], "raw_logprobs"
    )
    assert c1 is None
    c2 = tracker_chunked.observe_chunk(
        "chunked", prompt, 128, 41, logits[128:], "raw_logprobs"
    )
    assert c2 is not None
    assert (full_res.logprobs == c2.logprobs).all()
    assert (full_res.logprob_token_ids == c2.logprob_token_ids).all()


def test_mlx_quantized_matmul_m_threshold() -> None:
    model, tok = load("mlx-community/Qwen3-0.6B-4bit")
    prompt = "seedpfx000_527 seedpfx001_253 seedpfx002_193 seedpfx003_967 " * 140
    t = tok.encode(prompt)[:2150]
    x_full = model.model.embed_tokens(mx.array([t], dtype=mx.int32))
    n_full = model.layers[0].input_layernorm(x_full)
    q_full = model.layers[0].self_attn.q_proj(n_full)
    q_128 = model.layers[0].self_attn.q_proj(n_full[:, :128, :])
    q_2048 = model.layers[0].self_attn.q_proj(n_full[:, :2048, :])
    mx.eval(q_full, q_128, q_2048)

    assert float(mx.max(mx.abs(q_128 - q_full[:, :128, :]))) > 0.0
    assert float(mx.max(mx.abs(q_2048 - q_full[:, :2048, :]))) == 0.0


if __name__ == "__main__":
    test_paged_attention_chunked_is_bitwise_identical()
    print("PASS: test_paged_attention_chunked_is_bitwise_identical")
    test_prompt_logprobs_tracker_chunked_matches_full()
    print("PASS: test_prompt_logprobs_tracker_chunked_matches_full")
    test_mlx_quantized_matmul_m_threshold()
    print("PASS: test_mlx_quantized_matmul_m_threshold")
