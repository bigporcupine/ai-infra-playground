from playground.models import KvCacheRequest
from playground.simulations.kv_cache import MAX_CHART_POINTS, simulate_kv_cache


def test_kv_cache_formula_for_fp16() -> None:
    result = simulate_kv_cache(
        KvCacheRequest(
            layers=32,
            kv_heads=8,
            head_dim=128,
            prompt_tokens=128,
            generated_tokens=128,
            batch_size=1,
            precision="fp16",
        )
    )
    assert result.bytes_per_token == 131_072
    assert result.total_bytes == 33_554_432
    assert result.points[-1].tokens == 256
    assert result.points[-1].bytes == result.total_bytes


def test_kv_cache_scales_with_batch_size() -> None:
    base = KvCacheRequest(prompt_tokens=10, generated_tokens=10, batch_size=1)
    batched = base.model_copy(update={"batch_size": 4})
    assert simulate_kv_cache(batched).total_bytes == simulate_kv_cache(base).total_bytes * 4


def test_chart_points_are_bounded() -> None:
    result = simulate_kv_cache(KvCacheRequest(prompt_tokens=32768, generated_tokens=4096))
    assert len(result.points) <= MAX_CHART_POINTS + 1
    assert result.points[-1].tokens == result.total_tokens

