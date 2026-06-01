from playground.models import KvCachePoint, KvCacheRequest, KvCacheResponse

BYTES_PER_ELEMENT = {"fp32": 4, "fp16": 2, "int8": 1}
MAX_CHART_POINTS = 128


def _chart_tokens(total_tokens: int) -> list[int]:
    step = max(1, total_tokens // MAX_CHART_POINTS)
    tokens = list(range(step, total_tokens + 1, step))
    if not tokens or tokens[-1] != total_tokens:
        tokens.append(total_tokens)
    return tokens


def simulate_kv_cache(request: KvCacheRequest) -> KvCacheResponse:
    element_bytes = BYTES_PER_ELEMENT[request.precision]
    bytes_per_token = (
        2 * request.layers * request.kv_heads * request.head_dim * element_bytes
    )
    total_tokens = request.prompt_tokens + request.generated_tokens
    total_bytes = bytes_per_token * total_tokens * request.batch_size
    points = [
        KvCachePoint(tokens=tokens, bytes=bytes_per_token * tokens * request.batch_size)
        for tokens in _chart_tokens(total_tokens)
    ]
    mib = total_bytes / (1024 * 1024)
    summary = (
        f"{total_tokens:,} cached tokens across a batch of {request.batch_size} use "
        f"approximately {mib:,.2f} MiB. Cache memory grows linearly with sequence "
        "length and batch size."
    )
    formula = (
        "KV cache = 2 (K + V) x layers x tokens x KV heads x head dimension "
        "x bytes per element x batch size"
    )
    return KvCacheResponse(
        bytes_per_token=bytes_per_token,
        total_tokens=total_tokens,
        total_bytes=total_bytes,
        formula=formula,
        summary=summary,
        points=points,
    )

