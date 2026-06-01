"""A small, readable Transformer inference engine with an explicit KV cache.

This is intentionally tiny enough to inspect in one sitting. It performs real
decoder-only Transformer matrix operations with NumPy. The weights are
deterministically initialized rather than trained, so the generated text is
not useful language. The inference mechanics are the same ones a production
LLM runtime optimizes.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from playground.models import RealKvCacheResponse

FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class TinyConfig:
    vocab_size: int = 128
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ff_dim: int = 128

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class LayerCache:
    keys: FloatArray | None = None
    values: FloatArray | None = None


@dataclass
class KVCache:
    """Stores attention keys and values for every decoder layer."""

    layers: list[LayerCache]

    @classmethod
    def empty(cls, n_layers: int) -> KVCache:
        return cls(layers=[LayerCache() for _ in range(n_layers)])

    def append(
        self, layer: int, key: FloatArray, value: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Append one token's K/V tensors and return the full cached prefix."""
        slot = self.layers[layer]
        slot.keys = key if slot.keys is None else np.concatenate((slot.keys, key), axis=1)
        slot.values = value if slot.values is None else np.concatenate((slot.values, value), axis=1)
        return slot.keys, slot.values

    @property
    def tokens(self) -> int:
        keys = self.layers[0].keys
        return 0 if keys is None else keys.shape[1]

    @property
    def nbytes(self) -> int:
        return sum(
            0 if slot.keys is None else slot.keys.nbytes + slot.values.nbytes
            for slot in self.layers
        )


@dataclass
class Work:
    attention_scores: int = 0


@dataclass
class LayerWeights:
    q: FloatArray
    k: FloatArray
    v: FloatArray
    out: FloatArray
    ff_up: FloatArray
    ff_down: FloatArray


def _softmax(values: FloatArray) -> FloatArray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


class TinyTransformer:
    """Decoder-only Transformer used to demonstrate real autoregressive inference."""

    def __init__(self, config: TinyConfig = TinyConfig(), seed: int = 7) -> None:
        self.config = config
        rng = np.random.default_rng(seed)
        scale = np.float32(0.08)

        def weights(*shape: int) -> FloatArray:
            return (rng.standard_normal(shape).astype(np.float32) * scale).astype(np.float32)

        self.embedding = weights(config.vocab_size, config.d_model)
        self.layers = [
            LayerWeights(
                q=weights(config.d_model, config.d_model),
                k=weights(config.d_model, config.d_model),
                v=weights(config.d_model, config.d_model),
                out=weights(config.d_model, config.d_model),
                ff_up=weights(config.d_model, config.ff_dim),
                ff_down=weights(config.ff_dim, config.d_model),
            )
            for _ in range(config.n_layers)
        ]
        self.lm_head = weights(config.d_model, config.vocab_size)

    def _heads(self, values: FloatArray) -> FloatArray:
        return values.reshape(self.config.n_heads, 1, self.config.head_dim)

    def forward_token(self, token: int, cache: KVCache, work: Work) -> FloatArray:
        """Compute logits for one token and extend the cache at each layer."""
        hidden = self.embedding[token]
        for index, layer in enumerate(self.layers):
            residual = hidden
            normalized = hidden / np.sqrt(np.mean(hidden * hidden) + np.float32(1e-5))
            query = self._heads(normalized @ layer.q)
            key = self._heads(normalized @ layer.k)
            value = self._heads(normalized @ layer.v)
            keys, values = cache.append(index, key, value)

            work.attention_scores += self.config.n_heads * keys.shape[1]
            scores = (query @ keys.transpose(0, 2, 1)) / np.sqrt(self.config.head_dim)
            context = _softmax(scores.astype(np.float32)) @ values
            hidden = residual + context.reshape(self.config.d_model) @ layer.out

            residual = hidden
            normalized = hidden / np.sqrt(np.mean(hidden * hidden) + np.float32(1e-5))
            hidden = residual + np.tanh(normalized @ layer.ff_up) @ layer.ff_down
        return hidden @ self.lm_head

    def forward_sequence(self, tokens: list[int], cache: KVCache, work: Work) -> FloatArray:
        logits = np.zeros(self.config.vocab_size, dtype=np.float32)
        for token in tokens:
            logits = self.forward_token(token, cache, work)
        return logits


def encode(text: str) -> list[int]:
    return [byte % 128 for byte in text.encode("utf-8")]


def decode(tokens: list[int]) -> str:
    return "".join(chr(token) if 32 <= token < 127 else f"\\x{token:02x}" for token in tokens)


def generate_with_cache(
    model: TinyTransformer, prompt: list[int], max_new_tokens: int
) -> tuple[list[int], KVCache, Work]:
    """Prefill once, then decode one token at a time while retaining K/V tensors."""
    cache = KVCache.empty(model.config.n_layers)
    work = Work()
    logits = model.forward_sequence(prompt, cache, work)
    generated = []
    for _ in range(max_new_tokens):
        token = int(np.argmax(logits))
        generated.append(token)
        logits = model.forward_token(token, cache, work)
    return generated, cache, work


def generate_without_cache(
    model: TinyTransformer, prompt: list[int], max_new_tokens: int
) -> tuple[list[int], Work]:
    """Decode while discarding K/V tensors, forcing full-prefix recomputation."""
    tokens = prompt.copy()
    generated = []
    work = Work()
    for _ in range(max_new_tokens):
        scratch_cache = KVCache.empty(model.config.n_layers)
        logits = model.forward_sequence(tokens, scratch_cache, work)
        token = int(np.argmax(logits))
        tokens.append(token)
        generated.append(token)
    return generated, work


def benchmark(prompt: str, max_new_tokens: int) -> RealKvCacheResponse:
    model = TinyTransformer()
    prompt_tokens = encode(prompt)

    started = time.perf_counter()
    cached_tokens, cache, cached_work = generate_with_cache(model, prompt_tokens, max_new_tokens)
    cached_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    uncached_tokens, uncached_work = generate_without_cache(model, prompt_tokens, max_new_tokens)
    uncached_ms = (time.perf_counter() - started) * 1000

    return RealKvCacheResponse(
        prompt_tokens=len(prompt_tokens),
        generated_tokens=cached_tokens,
        generated_text=decode(cached_tokens),
        outputs_match=cached_tokens == uncached_tokens,
        cached_ms=round(cached_ms, 3),
        uncached_ms=round(uncached_ms, 3),
        latency_speedup=round(uncached_ms / cached_ms, 2),
        cached_attention_scores=cached_work.attention_scores,
        uncached_attention_scores=uncached_work.attention_scores,
        attention_work_reduction=round(
            1 - (cached_work.attention_scores / uncached_work.attention_scores), 4
        ),
        cache_tokens=cache.tokens,
        cache_bytes=cache.nbytes,
        explanation=(
            "Both paths execute the same Transformer and choose the same tokens. "
            "The cached path retains per-layer K/V tensors after prefill, while the "
            "uncached path recomputes the full prefix before every generated token."
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="KV cache makes decoding")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.prompt, args.max_new_tokens).model_dump(), indent=2))


if __name__ == "__main__":
    main()
