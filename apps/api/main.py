from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from playground.experiments.kv_cache_real import benchmark
from playground.models import (
    KvCacheRequest,
    KvCacheResponse,
    RealKvCacheRequest,
    RealKvCacheResponse,
    SystemInfo,
)
from playground.simulations.kv_cache import simulate_kv_cache
from playground.system import get_system_info

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="AI Infra Playground",
    description="Local-first labs for learning LLM inference infrastructure.",
    version="0.1.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/system", response_model=SystemInfo)
def system_info() -> SystemInfo:
    return get_system_info()


@app.post("/api/labs/kv-cache/simulate", response_model=KvCacheResponse)
def kv_cache_simulation(request: KvCacheRequest) -> KvCacheResponse:
    return simulate_kv_cache(request)


@app.post("/api/labs/kv-cache/benchmark", response_model=RealKvCacheResponse)
def kv_cache_benchmark(request: RealKvCacheRequest) -> RealKvCacheResponse:
    return benchmark(request.prompt, request.max_new_tokens)
