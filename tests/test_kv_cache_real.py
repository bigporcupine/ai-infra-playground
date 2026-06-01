from playground.experiments.kv_cache_real import (
    KVCache,
    TinyTransformer,
    Work,
    benchmark,
    encode,
    generate_with_cache,
    generate_without_cache,
)


def test_cache_appends_one_token_per_forward_pass() -> None:
    model = TinyTransformer()
    cache = KVCache.empty(model.config.n_layers)
    work = Work()
    model.forward_token(42, cache, work)
    model.forward_token(43, cache, work)
    assert cache.tokens == 2
    assert cache.nbytes == 2 * model.config.n_layers * 2 * model.config.d_model * 4


def test_cached_and_uncached_generation_match() -> None:
    model = TinyTransformer()
    prompt = encode("hello cache")
    cached, _, cached_work = generate_with_cache(model, prompt, 12)
    uncached, uncached_work = generate_without_cache(model, prompt, 12)
    assert cached == uncached
    assert cached_work.attention_scores < uncached_work.attention_scores


def test_benchmark_reports_real_attention_work_reduction() -> None:
    result = benchmark("KV cache", 8)
    assert result.outputs_match is True
    assert result.cache_tokens == len("KV cache") + 8
    assert result.attention_work_reduction > 0
