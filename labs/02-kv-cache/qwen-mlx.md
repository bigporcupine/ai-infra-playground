# Extension: Qwen KV Cache on MLX

## Goal

Run a pretrained Qwen model on Apple Silicon and measure three practical KV
cache tradeoffs:

1. **Prompt length:** longer prompts increase the cost of building the cache
   during prefill.
2. **Output length:** longer generations reveal steady-state decode
   throughput.
3. **Rotating-cache capacity:** smaller fixed-size caches use less unified
   memory but retain less context.

This extension uses the public `mlx-lm` command-line interface. The default
checkpoint is:

```text
mlx-community/Qwen3-4B-Instruct-2507-4bit
```

It is a quantized MLX-compatible Qwen model suitable for a 16 GB Apple Silicon
Mac. The first inference run downloads the model weights from Hugging Face.

## Inspect the Plan

Start without downloading a model:

```bash
make qwen-kv-cache-plan
```

The dry run prints every command in the experiment matrix.

## Install the Optional Runtime

```bash
make install-mlx
```

This installs `mlx-lm` and its Apple Silicon MLX runtime alongside the base
playground dependencies.

## Run a Small First Sweep

Start with a short run:

```bash
python3 -m uv run python -m playground.experiments.qwen_kv_cache \
  --prompt-lengths 128,512 \
  --output-lengths 32 \
  --cache-sizes 256,512
```

When that works, run the complete default sweep:

```bash
make qwen-kv-cache
```

Raw command output is saved under `results/qwen-kv-cache/`. The runner also
writes `report.md` with prompt throughput, decode throughput, and peak memory.

## What the Runner Executes

For prefill and decode throughput, it uses the official benchmark command:

```bash
mlx_lm.benchmark \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  -p 512 \
  -g 32
```

For rotating-cache capacity, it uses:

```bash
mlx_lm.generate \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit \
  --max-kv-size 512 \
  --max-tokens 32 \
  --prompt -
```

For the rotating-cache runs, the runner pipes in a generated long prompt. Its
first line contains a project reference color, followed by enough filler text
to push that early fact out of smaller caches. Compare whether Qwen still
returns the color at each cache capacity.

## Reading the Results

| Observation | Meaning |
| --- | --- |
| Prompt throughput is relatively stable while prefill time rises | Building the initial cache costs work proportional to prompt length |
| Decode throughput stays near a steady rate | Each new token reuses earlier K/V tensors |
| Smaller `--max-kv-size` reduces memory pressure | The rotating cache retains fewer tokens |
| Very small `--max-kv-size` changes long-context answers | Older context was evicted |
| A 4-bit model still consumes KV-cache memory | Weight quantization and KV-cache storage are separate concerns |

`mlx_lm.benchmark` reports throughput and memory for the loaded model. The
rotating-cache runs are qualitative first: compare generated answers and
system memory pressure while changing `--max-kv-size`.

## Verified Smoke Result

On a 16 GB Apple Silicon Mac, a short run of
`mlx-community/Qwen3-4B-Instruct-2507-4bit` produced:

| Experiment | Prompt tok/s | Decode tok/s | Peak MLX memory |
| --- | ---: | ---: | ---: |
| 128-token benchmark | 247.05 | 33.35 | 2.57 GB |
| Rotating cache: `256` tokens | 238.02 | 32.66 | 3.18 GB |
| Rotating cache: `4096` tokens | 254.82 | 34.56 | 3.18 GB |

The generated long prompt began with the reference color `ultramarine` and
then added roughly 2,300 tokens of filler. With a `4096`-token cache, Qwen
answered `ultramarine`. With a `256`-token rotating cache, it no longer
returned the early fact.

This is a context-retention conclusion. The peak-memory difference between the
two rotating-cache runs was within measurement noise because model weights and
other allocations dominate this short smoke test. Use longer controlled runs
before making a memory-savings claim.

## Important Boundary

`--max-kv-size` tests a rotating fixed-size cache. It does not disable KV
caching. To understand cache-versus-recomputation mechanics, use the adjacent
inspectable NumPy lab in [README.md](README.md), which includes both paths.

## Useful Follow-Up Experiments

- Reuse a long document prefix with `mlx_lm.cache_prompt`.
- Compare Qwen 4-bit and 8-bit checkpoints.
- Add process-level peak-memory sampling to the runner.
- Add deterministic answer checks for prompts where cache eviction should not
  alter the response.

## Official References

- [`mlx-lm` README](https://github.com/ml-explore/mlx-lm)
- [`mlx-lm` benchmark notes](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/BENCHMARKS.md)
