# Experiment Runners

Experiment runners orchestrate backend workloads for inference basics,
quantization, batching, prefix caching, speculative decoding, and
observability.

`kv_cache_real.py` is the first runnable experiment. It implements a tiny
decoder-only Transformer and explicit KV cache with NumPy so the complete
inference path stays readable. Keep future workload definitions separate from
backend adapters so a lab can run against the inspectable model, `llama.cpp`,
or MLX where appropriate.
