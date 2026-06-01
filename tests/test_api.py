from fastapi.testclient import TestClient

from apps.api.main import app

client = TestClient(app)


def test_health() -> None:
    assert client.get("/api/health").json() == {"status": "ok"}


def test_index_serves_playground_ui() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Write a Real KV Cache" in response.text
    assert 'aria-live="polite"' in response.text


def test_kv_cache_endpoint() -> None:
    response = client.post(
        "/api/labs/kv-cache/simulate",
        json={
            "layers": 32,
            "kv_heads": 8,
            "head_dim": 128,
            "prompt_tokens": 128,
            "generated_tokens": 128,
            "batch_size": 1,
            "precision": "fp16",
        },
    )
    assert response.status_code == 200
    assert response.json()["total_bytes"] == 33_554_432


def test_kv_cache_endpoint_validates_input() -> None:
    response = client.post(
        "/api/labs/kv-cache/simulate",
        json={"generated_tokens": 0},
    )
    assert response.status_code == 422


def test_real_kv_cache_benchmark_endpoint() -> None:
    response = client.post(
        "/api/labs/kv-cache/benchmark",
        json={"prompt": "cache me", "max_new_tokens": 4},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["outputs_match"] is True
    assert result["cache_tokens"] == 12
    assert result["uncached_attention_scores"] > result["cached_attention_scores"]
