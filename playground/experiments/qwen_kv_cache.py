"""Plan and run Qwen KV-cache experiments through the public mlx-lm CLI.

The first run downloads the selected MLX-compatible Qwen checkpoint from
Hugging Face. Use --dry-run to inspect every command before downloading a
model or starting a benchmark.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DEFAULT_RESULTS = Path("results/qwen-kv-cache")


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    command: list[str]
    stdin: str | None = None


def benchmark_command(model: str, prompt_tokens: int, generated_tokens: int) -> list[str]:
    return [
        "mlx_lm.benchmark",
        "--model",
        model,
        "-p",
        str(prompt_tokens),
        "-g",
        str(generated_tokens),
    ]


def rotating_cache_command(
    model: str,
    max_kv_size: int,
    generated_tokens: int,
) -> list[str]:
    return [
        "mlx_lm.generate",
        "--model",
        model,
        "--max-kv-size",
        str(max_kv_size),
        "--max-tokens",
        str(generated_tokens),
        "--prompt",
        "-",
    ]


def eviction_prompt() -> str:
    """Create a long prompt whose earliest fact may be evicted by a small cache."""
    filler = "\n".join(
        f"Archive record {index}: routine telemetry remained within the expected range."
        for index in range(160)
    )
    return (
        "The project's reference color is ultramarine. Remember it exactly.\n"
        f"{filler}\n"
        "What is the project's reference color? Answer with only the color."
    )


def build_experiments(
    model: str,
    prompt_lengths: list[int],
    output_lengths: list[int],
    cache_sizes: list[int],
) -> list[Experiment]:
    experiments = []
    for prompt_tokens in prompt_lengths:
        experiments.append(
            Experiment(
                name=f"prompt-{prompt_tokens}",
                question="How does prefill cost change as the prompt gets longer?",
                command=benchmark_command(model, prompt_tokens, output_lengths[0]),
            )
        )
    # The first output length is already covered by every prompt-length run.
    for generated_tokens in output_lengths[1:]:
        experiments.append(
            Experiment(
                name=f"decode-{generated_tokens}",
                question="How stable is decode throughput during longer generation?",
                command=benchmark_command(model, prompt_lengths[0], generated_tokens),
            )
        )
    for cache_size in cache_sizes:
        experiments.append(
            Experiment(
                name=f"rotating-cache-{cache_size}",
                question="How does a fixed-size rotating cache affect memory and retained context?",
                command=rotating_cache_command(
                    model,
                    cache_size,
                    output_lengths[0],
                ),
                stdin=eviction_prompt(),
            )
        )
    return experiments


def command_text(command: list[str]) -> str:
    rendered = shlex.join(command)
    return f"cat <generated-long-prompt> | {rendered}" if command[-1] == "-" else rendered


def find_cli(name: str) -> str | None:
    executable = shutil.which(name)
    if executable is not None:
        return executable
    sibling = Path(sys.executable).parent / name
    return str(sibling) if sibling.exists() else None


def ensure_mlx_lm() -> None:
    if find_cli("mlx_lm.benchmark") is None or find_cli("mlx_lm.generate") is None:
        raise SystemExit(
            "mlx-lm is not installed. Run `make install-mlx`, then retry. "
            "Use `make qwen-kv-cache-plan` first if you only want to inspect the commands."
        )


def ensure_metal_access() -> None:
    result = subprocess.run(
        [sys.executable, "-c", "import mlx.core as mx; print(mx.default_device())"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(
            "MLX could not access the Metal GPU. Run this command from a normal macOS "
            "Terminal session on an Apple Silicon Mac, not a headless or sandboxed shell."
        )


def extract_metrics(output: str) -> dict[str, float]:
    patterns = {
        "prompt_tps": [r"prompt_tps=([\d.]+)", r"Prompt: \d+ tokens, ([\d.]+) tokens-per-sec"],
        "generation_tps": [
            r"generation_tps=([\d.]+)",
            r"Generation: \d+ tokens, ([\d.]+) tokens-per-sec",
        ],
        "peak_memory_gb": [r"peak_memory=([\d.]+)", r"Peak memory: ([\d.]+) GB"],
    }
    metrics = {}
    for name, candidates in patterns.items():
        for pattern in candidates:
            matches = re.findall(pattern, output)
            if matches:
                metrics[name] = float(matches[-1])
                break
    return metrics


def run_experiment(experiment: Experiment, results_dir: Path) -> dict[str, object]:
    print(f"\n[{experiment.name}] {experiment.question}")
    print(f"$ {command_text(experiment.command)}")
    executable = find_cli(experiment.command[0])
    if executable is None:
        raise SystemExit(f"Could not find {experiment.command[0]!r}. Run `make install-mlx`.")
    resolved_command = [executable, *experiment.command[1:]]
    result = subprocess.run(
        resolved_command,
        capture_output=True,
        input=experiment.stdin,
        text=True,
    )
    record = {
        "name": experiment.name,
        "question": experiment.question,
        "command": experiment.command,
        "stdin_chars": len(experiment.stdin or ""),
        "returncode": result.returncode,
        "metrics": extract_metrics(result.stdout),
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    (results_dir / f"{experiment.name}.json").write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )
    if result.stdout:
        print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip(), file=sys.stderr)
    if result.returncode != 0:
        raise SystemExit(f"Experiment {experiment.name!r} failed. See {results_dir}.")
    return record


def write_report(records: list[dict[str, object]], results_dir: Path) -> None:
    lines = [
        "# Qwen KV-Cache Experiment Report",
        "",
        "| Experiment | Prompt tok/s | Decode tok/s | Peak memory GB |",
        "| --- | ---: | ---: | ---: |",
    ]
    for record in records:
        metrics = record["metrics"]
        assert isinstance(metrics, dict)
        lines.append(
            f"| {record['name']} | {metrics.get('prompt_tps', '-')} | "
            f"{metrics.get('generation_tps', '-')} | {metrics.get('peak_memory_gb', '-')} |"
        )
    lines.extend(
        [
            "",
            "Raw command output is stored in the adjacent JSON files.",
            "Compare rotating-cache answers to see whether early context survived eviction.",
        ]
    )
    (results_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_csv_ints(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("provide one or more positive comma-separated integers")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt-lengths", type=parse_csv_ints, default=[128, 512, 2048])
    parser.add_argument("--output-lengths", type=parse_csv_ints, default=[32, 128])
    parser.add_argument("--cache-sizes", type=parse_csv_ints, default=[256, 512, 2048, 4096])
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without installing mlx-lm, downloading a model, or running inference.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiments = build_experiments(
        args.model,
        args.prompt_lengths,
        args.output_lengths,
        args.cache_sizes,
    )
    print(f"Qwen KV-cache experiment plan: {args.model}")
    for experiment in experiments:
        print(f"\n[{experiment.name}] {experiment.question}")
        print(f"$ {command_text(experiment.command)}")
    if args.dry_run:
        return

    ensure_mlx_lm()
    ensure_metal_access()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    records = [run_experiment(experiment, args.results_dir) for experiment in experiments]
    (args.results_dir / "summary.json").write_text(
        json.dumps(records, indent=2),
        encoding="utf-8",
    )
    write_report(records, args.results_dir)
    print(f"\nSaved {len(records)} experiment records to {args.results_dir}.")


if __name__ == "__main__":
    main()
