.PHONY: install install-mlx playground kv-cache-real qwen-kv-cache qwen-kv-cache-plan test format

UV := $(shell command -v uv 2>/dev/null || echo "python3 -m uv")
export UV_CACHE_DIR ?= .uv-cache

install:
	$(UV) sync --extra dev

install-mlx:
	$(UV) sync --extra dev --extra mlx

playground:
	$(UV) run uvicorn apps.api.main:app --reload --host 127.0.0.1 --port 8000

kv-cache-real:
	$(UV) run python -m playground.experiments.kv_cache_real

qwen-kv-cache-plan:
	$(UV) run python -m playground.experiments.qwen_kv_cache --dry-run

qwen-kv-cache:
	$(UV) run python -m playground.experiments.qwen_kv_cache

test:
	$(UV) run pytest

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .
