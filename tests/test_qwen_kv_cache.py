from playground.experiments.qwen_kv_cache import (
    benchmark_command,
    build_experiments,
    eviction_prompt,
    extract_metrics,
    find_cli,
    parse_csv_ints,
    rotating_cache_command,
)


def test_benchmark_command_uses_public_mlx_lm_cli() -> None:
    assert benchmark_command("model", 512, 32) == [
        "mlx_lm.benchmark",
        "--model",
        "model",
        "-p",
        "512",
        "-g",
        "32",
    ]


def test_rotating_cache_command_exposes_max_kv_size() -> None:
    command = rotating_cache_command("model", 2048, 32)
    assert command == [
        "mlx_lm.generate",
        "--model",
        "model",
        "--max-kv-size",
        "2048",
        "--max-tokens",
        "32",
        "--prompt",
        "-",
    ]


def test_default_sweep_has_prompt_decode_and_cache_capacity_experiments() -> None:
    experiments = build_experiments("model", [128, 512], [32, 128], [256, 4096])
    assert [experiment.name for experiment in experiments] == [
        "prompt-128",
        "prompt-512",
        "decode-128",
        "rotating-cache-256",
        "rotating-cache-4096",
    ]


def test_parse_csv_ints() -> None:
    assert parse_csv_ints("128, 512,2048") == [128, 512, 2048]


def test_eviction_prompt_keeps_fact_at_start_of_long_context() -> None:
    prompt = eviction_prompt()
    assert prompt.startswith("The project's reference color is ultramarine.")
    assert len(prompt) > 5000


def test_extract_metrics_supports_benchmark_output() -> None:
    metrics = extract_metrics(
        "Averages: prompt_tps=123.400, generation_tps=56.700, peak_memory=3.210"
    )
    assert metrics == {
        "prompt_tps": 123.4,
        "generation_tps": 56.7,
        "peak_memory_gb": 3.21,
    }


def test_find_cli_uses_active_environment_scripts(tmp_path, monkeypatch) -> None:
    scripts = tmp_path / "bin"
    scripts.mkdir()
    executable = scripts / "mlx_lm.generate"
    executable.touch()
    monkeypatch.setattr("playground.experiments.qwen_kv_cache.shutil.which", lambda _: None)
    monkeypatch.setattr(
        "playground.experiments.qwen_kv_cache.sys.executable",
        str(scripts / "python"),
    )
    assert find_cli("mlx_lm.generate") == str(executable)
