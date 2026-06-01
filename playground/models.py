from typing import Literal

from pydantic import BaseModel, Field


class SystemInfo(BaseModel):
    platform: str
    machine: str
    processor: str
    apple_silicon: bool
    memory_bytes: int | None


class KvCacheRequest(BaseModel):
    layers: int = Field(default=32, ge=1, le=256)
    kv_heads: int = Field(default=8, ge=1, le=256)
    head_dim: int = Field(default=128, ge=1, le=1024)
    prompt_tokens: int = Field(default=128, ge=0, le=32768)
    generated_tokens: int = Field(default=128, ge=1, le=4096)
    batch_size: int = Field(default=1, ge=1, le=128)
    precision: Literal["fp32", "fp16", "int8"] = "fp16"


class KvCachePoint(BaseModel):
    tokens: int
    bytes: int


class KvCacheResponse(BaseModel):
    bytes_per_token: int
    total_tokens: int
    total_bytes: int
    formula: str
    summary: str
    points: list[KvCachePoint]


class RealKvCacheRequest(BaseModel):
    prompt: str = Field(default="KV cache makes decoding", min_length=1, max_length=96)
    max_new_tokens: int = Field(default=24, ge=1, le=48)


class RealKvCacheResponse(BaseModel):
    prompt_tokens: int
    generated_tokens: list[int]
    generated_text: str
    outputs_match: bool
    cached_ms: float
    uncached_ms: float
    latency_speedup: float
    cached_attention_scores: int
    uncached_attention_scores: int
    attention_work_reduction: float
    cache_tokens: int
    cache_bytes: int
    explanation: str
