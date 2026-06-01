# Lab 02: Write a Real KV Cache

## Goal

Learn KV caching by changing working inference code. This lab runs a small
decoder-only Transformer with actual attention matrix operations. It compares:

- **Cached decode:** prefill the prompt once, retain each layer's key/value
  tensors, then append one tensor pair per generated token.
- **Uncached decode:** discard those tensors and recompute the full prefix
  before each generated token.

The model uses deterministic initialized weights rather than trained weights,
so generated text is not meaningful language. The cache behavior, attention
math, generated-token comparison, timing, and work counters are real.

## Run It

```bash
make install
make kv-cache-real
```

Try a longer decode:

```bash
python3 -m uv run python -m playground.experiments.kv_cache_real \
  --prompt "The important prefix stays the same" \
  --max-new-tokens 40
```

You can also run `make playground`, open
[http://127.0.0.1:8000](http://127.0.0.1:8000), and use **Compare real
inference**.

## Read the Code

Open `playground/experiments/kv_cache_real.py` and follow this path:

1. `LayerCache` stores the key and value arrays for one decoder layer.
2. `KVCache.append()` concatenates the newest token's tensors onto that layer.
3. `TinyTransformer.forward_token()` computes Q, K, and V, appends K/V, and
   attends over the cached prefix.
4. `generate_with_cache()` performs prefill once and then decodes incrementally.
5. `generate_without_cache()` throws away the cache and recomputes every prefix.
6. `benchmark()` proves both paths return identical token IDs and reports the
   attention work avoided by caching.

The central implementation is deliberately small:

```python
def append(self, layer, key, value):
    slot = self.layers[layer]
    slot.keys = key if slot.keys is None else np.concatenate((slot.keys, key), axis=1)
    slot.values = value if slot.values is None else np.concatenate((slot.values, value), axis=1)
    return slot.keys, slot.values
```

Production runtimes avoid concatenating arrays for every token. They
preallocate storage or manage fixed-size pages. Concatenation is used here
because it makes the first correct implementation obvious.

## Exercises

1. Print `cache.tokens` after each decode step.
2. Replace repeated concatenation with preallocated arrays and a write offset.
3. Add a maximum context length and evict older tokens to create a rotating
   cache.
4. Store cache tensors in a lower-precision format and compare memory use.
5. Add fixed-size blocks to build a small paged KV cache.

## Supporting Calculator

The browser page also includes a production-size estimator:

```text
KV cache bytes =
  2 (K + V)
  x layers
  x cached tokens
  x KV heads
  x head dimension
  x bytes per element
  x batch size
```

That calculator is an estimate. The code-first benchmark above it runs real
attention inference.

## Next Step: Pretrained Models

The inspectable model is the learning implementation. Continue with the
[Qwen MLX extension](qwen-mlx.md) to run a pretrained Qwen checkpoint on Apple
Silicon.

- `llama.cpp` with a compact GGUF model for Metal-backed measurements.
- `mlx-lm` with Qwen for Apple Silicon-specific cache experiments.

Those runtimes are useful after the cache implementation is understood because
their production optimizations intentionally hide more of the mechanics.
