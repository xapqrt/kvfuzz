# kvfuzz

Differential and stateful KV-cache fuzzer for local LLM inference engines (`vllm-metal`, `llama-server`, `mlx-lm`, and a deterministic `mock-buggy` CI target).

## Overview

`kvfuzz` tests prefix caching, KV-cache block reuse, stream cancellation, memory pressure eviction, cross-request isolation, and structured grammar decoding by running mutated operation schedules against two configurations of an engine:

- **ORACLE mode**: prefix caching disabled, deterministic single-request execution.
- **STRESS mode**: prefix caching enabled, concurrent/interleaved execution, memory pressure, and cancellation.

Divergences in teacher-forced logprobs, coarse KL lower bounds, $L_\infty$ logprob error, high-margin argmax flips, canary leaks, grammar violations, or server crashes/hangs are automatically minimized via delta debugging and recorded as reproducible `BugReport` artifacts.

## Setup

```bash
uv sync
```

## Configuration Profiles

- `configs/mock_ci.yaml` — Fast deterministic CI profile targeting the built-in `mock_buggy` server.
- `configs/vllm_metal_stress.yaml` — Stress profile for `vllm-metal` on Apple Silicon.
- `configs/llama_server_stress.yaml` — Stress profile for `llama.cpp` (`llama-server`).
- `configs/mlx_lm_stress.yaml` — Stress profile for `mlx-lm` server.

## Usage

```bash
uv run kvfuzz --help
```

## Quick demo

Run the built-in deterministic target: a 25-schedule campaign against `mock_buggy`
(its planted KV-cache bugs are found and minimized in under a minute, no model download).

```bash
uv run kvfuzz fuzz -c configs/mock_ci.yaml
```

## Development

```bash
uv run ruff check src/
uv run mypy src/
uv run pytest
```

No `uv`? `pip install -e . "pytest>=8" "pytest-asyncio>=0.23"` works the same.
