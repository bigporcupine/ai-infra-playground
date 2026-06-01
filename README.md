# AI Infra Playground

AI Infra Playground is a local-first, interactive lab for learning how modern
LLM inference systems work. It is designed for macOS users, especially people
with Apple Silicon laptops, who want to experiment with KV caches, latency,
throughput, batching, quantization, scheduling, prefix caching, and speculative
decoding without needing a GPU cluster.

The first release ships with a readable decoder-only Transformer, an explicit
KV-cache implementation, a cached-versus-uncached inference benchmark, a
supporting memory calculator, and a browser UI. The tiny model performs real
attention matrix operations with deterministic initialized weights. Its output
is intentionally not useful language; its inference mechanics are inspectable.

## Quick Start

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
make install
make playground
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Run the checks with:

```bash
make test
```

Run the same real KV-cache benchmark directly from the terminal:

```bash
make kv-cache-real
```

Inspect the pretrained Qwen experiment plan:

```bash
make qwen-kv-cache-plan
```

![Write a Real KV Cache preview](docs/playground-preview.jpg)

## Product Shape

The playground is a browser-based collection of guided experiments. Each lab
should include:

- A short explanation
- A runnable workload
- Live metrics and visualizations
- Knobs to change
- A "what changed and why?" summary
- A reproducible CLI or API equivalent

The initial KV-cache lab begins with actual Transformer inference. You can edit
`KVCache.append()`, run cached and uncached decoding paths, and verify that
both produce identical tokens while cached decoding performs less attention
work. A supporting calculator scales the cache-memory formula to larger model
dimensions. The optional Qwen MLX extension connects the same ideas to a
pretrained model on Apple Silicon. Future adapters can add pretrained GGUF
models through `llama.cpp`.

## Recommended Stack

- Runtime: Python 3.12
- Initial API: FastAPI
- Initial UI: dependency-free HTML, CSS, and JavaScript served by FastAPI
- Model backend: `llama.cpp` first, because it exposes inference controls and
  runs well with Metal
- Secondary backend: MLX for Apple Silicon-specific experiments
- Packaging: `uv` and `make`; Docker stays optional
- Metrics: lightweight in-process collection first; optional Prometheus and
  Grafana later
- Models: small GGUF models downloaded through a future setup command

Docker is deliberately optional. Metal acceleration and host unified-memory
behavior are part of the learning experience.

## Labs

1. **Inference Basics**
   - Prefill versus decode
   - Time to first token, inter-token latency, and throughput
   - Prompt length and output length

2. **Write a Real KV Cache**
   - Write a per-layer `KVCache` and append key/value tensors during attention
   - Compare real cached and uncached autoregressive decoding
   - Verify identical generated tokens while measuring reduced attention work
   - Visualize estimated cache growth for larger model dimensions
   - Change context length, batch size, precision, and model dimensions
   - Explain memory estimates with formulas

3. **Quantization Lab**
   - Compare FP16, Q8, Q4, and smaller variants
   - Track model size, memory use, latency, and output differences

4. **Batching and Scheduling**
   - Static batching versus continuous batching
   - Queue requests and visualize latency tradeoffs
   - Demonstrate head-of-line blocking

5. **Prefix Caching**
   - Send prompts with shared prefixes
   - Show reused versus recomputed tokens
   - Measure the effect on time to first token

6. **Speculative Decoding**
   - Use a small draft model and a target model
   - Visualize accepted and rejected draft tokens

7. **Observability**
   - Export metrics
   - Add traces for prefill, decode, queueing, and cache operations
   - Provide a small Grafana dashboard as an optional extension

See [labs/README.md](labs/README.md) for lab status and implementation notes.
The [Qwen MLX extension](labs/02-kv-cache/qwen-mlx.md) runs cache-capacity and
throughput sweeps against a pretrained Qwen checkpoint.

## Architecture

```mermaid
flowchart LR
    UI["Interactive Web UI"] --> API["FastAPI Control Plane"]
    CLI["CLI Labs"] --> API
    API --> Runner["Experiment Runner"]
    Runner --> Tiny["Inspectable Tiny Transformer"]
    Runner --> Backend["Inference Backend Adapter"]
    Backend --> Llama["llama.cpp + Metal"]
    Backend --> MLX["MLX"]
    Runner --> Metrics["Metrics Collector"]
    Metrics --> UI
    Metrics --> Export["Optional Prometheus Export"]
```

Backend adapters let educational simulations and real inference engines
coexist. Concepts such as paged attention and multi-GPU parallelism are hard to
demonstrate faithfully on one Mac, so those should begin as simulations and be
clearly labeled.

## Project Layout

```text
ai-infra-playground/
  apps/
    api/                  # FastAPI app and static web UI
  playground/
    backends/             # Future llama.cpp and MLX adapters
    experiments/          # Future real experiment runners
    metrics/              # Future metrics exporters
    simulations/          # Supporting estimators that run on any Mac
  labs/
    01-inference-basics/
    02-kv-cache/
    03-quantization/
  tests/
  Makefile
  README.md
```

## Delivery Plan

1. **Foundation**
   - Setup script, model downloader, FastAPI service, and basic UI
   - Detect Apple Silicon and available memory
   - Run real cached and uncached attention through the inspectable tiny model

2. **First Useful Release**
   - KV Cache implementation, benchmark, and supporting memory estimator
   - Live charts for latency, throughput, token count, and estimated cache
     memory
   - Guided explanations and CLI examples
   - Optional Qwen MLX benchmark track for pretrained-model measurements

3. **Systems Concepts**
   - Quantization, batching, prefix caching, and scheduling
   - Add simulated paged KV cache with a page-allocation visualization

4. **Advanced Experiments**
   - Speculative decoding
   - MLX backend
   - Optional metrics export and benchmark reports

5. **Polish**
   - Automated setup for macOS
   - Tested laptop profiles: 16 GB, 32 GB, and 64 GB unified memory
   - Documentation that distinguishes real measurements from simulations

## Scope

The first track focuses on inference infrastructure. Training infrastructure,
distributed collectives, fine-tuning, and GPU-cluster orchestration are useful
future tracks, but they are intentionally outside the initial release.

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) before
opening a pull request. New labs should stay runnable on a laptop and state
clearly whether each metric is simulated, estimated, or measured.

## License

[MIT](LICENSE)
