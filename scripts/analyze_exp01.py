from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_results(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def find_result(results: list[dict[str, Any]], model: str, time_mode: str) -> dict[str, Any]:
    for result in results:
        if result["model"] == model and result["time_mode"] == time_mode:
            return result
    raise KeyError((model, time_mode))


def format_analysis(payload: dict[str, Any]) -> str:
    results = payload["results"]
    lines = [
        "Experiment 01 analysis",
        "=====================",
        f"steps: {payload['config']['steps']}",
        f"seq_len: {payload['config']['seq_len']}",
        f"hidden_dim: {payload['config']['hidden_dim']}",
        f"key_type: {payload['config']['key_type']}",
        "",
        "Overall results:",
        "model time_mode params mse cosine acc@0.9 acc@0.8 seconds",
    ]
    for result in results:
        lines.append(
            f"{result['model']:>4} {result['time_mode']:>7} {result['params']:>7} "
            f"{result['mse']:.5f} {result['cosine']:.4f} "
            f"{result['accuracy_cos_0_9']:.4f} {result['accuracy_cos_0_8']:.4f} "
            f"{result['seconds']:.1f}"
        )

    lines.extend(["", "Time ablation (time - no_time):", "model delta_mse delta_cosine delta_acc@0.9"])
    comparisons: dict[str, Any] = {}
    for model in sorted({result["model"] for result in results}):
        time_result = find_result(results, model, "time")
        no_time_result = find_result(results, model, "no_time")
        comparison = {
            "delta_mse": time_result["mse"] - no_time_result["mse"],
            "delta_cosine": time_result["cosine"] - no_time_result["cosine"],
            "delta_accuracy_cos_0_9": time_result["accuracy_cos_0_9"] - no_time_result["accuracy_cos_0_9"],
        }
        comparisons[model] = comparison
        lines.append(
            f"{model:>4} {comparison['delta_mse']:+.5f} "
            f"{comparison['delta_cosine']:+.4f} {comparison['delta_accuracy_cos_0_9']:+.4f}"
        )

    lines.extend(["", "Delay-bin cosine similarity:"])
    delay_names = ["0-1", "1-10", "10-100", "100-1k", "1k+"]
    lines.append("model time_mode " + " ".join(f"{name:>8}" for name in delay_names))
    for result in results:
        values = []
        for name in delay_names:
            metrics = result["by_delay"].get(name, {})
            values.append(f"{metrics.get('cosine', float('nan')):.4f}" if metrics.get("count", 0) else "NA")
        lines.append(f"{result['model']:>4} {result['time_mode']:>7} " + " ".join(f"{value:>8}" for value in values))

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze experiment 01 summary")
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    payload = load_results(args.summary)
    output_dir = args.output_dir or args.summary.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    results = payload["results"]
    comparisons: dict[str, Any] = {}
    for model in sorted({result["model"] for result in results}):
        time_result = find_result(results, model, "time")
        no_time_result = find_result(results, model, "no_time")
        comparisons[model] = {
            "delta_mse": time_result["mse"] - no_time_result["mse"],
            "delta_cosine": time_result["cosine"] - no_time_result["cosine"],
            "delta_accuracy_cos_0_9": time_result["accuracy_cos_0_9"] - no_time_result["accuracy_cos_0_9"],
        }

    analysis = {"comparisons": comparisons, "results": results}
    with (output_dir / "analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(analysis, handle, ensure_ascii=False, indent=2)
    text = format_analysis(payload)
    (output_dir / "analysis.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
