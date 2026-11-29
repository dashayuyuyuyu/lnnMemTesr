from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_results(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    seed = payload["config"]["seed"]
    results = []
    for result in payload["results"]:
        item = dict(result)
        item["seed"] = seed
        results.append(item)
    return results


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment 01 across seeds")
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    all_results: list[dict[str, Any]] = []
    for path in args.summaries:
        all_results.extend(load_results(path))

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for result in all_results:
        groups[(result["model"], result["time_mode"])].append(result)

    aggregate: list[dict[str, Any]] = []
    for (model, time_mode), rows in sorted(groups.items()):
        item: dict[str, Any] = {
            "model": model,
            "time_mode": time_mode,
            "seeds": sorted(row["seed"] for row in rows),
            "n_seeds": len(rows),
            "params": rows[0]["params"],
        }
        for metric in ["mse", "cosine", "accuracy_cos_0_9", "accuracy_cos_0_8", "seconds"]:
            mean, std = mean_std([float(row[metric]) for row in rows])
            item[f"{metric}_mean"] = mean
            item[f"{metric}_std"] = std
        aggregate.append(item)

    by_seed: dict[tuple[int, str], dict[str, Any]] = {}
    for row in all_results:
        by_seed[(row["seed"], row["model"])] = row

    comparisons: dict[str, Any] = {}
    for model in sorted({row["model"] for row in all_results}):
        seeds = sorted({row["seed"] for row in all_results if row["model"] == model})
        deltas = {
            "delta_mse": [],
            "delta_cosine": [],
            "delta_accuracy_cos_0_9": [],
        }
        for seed in seeds:
            time_row = by_seed[(seed, model)]
            no_time_row = next(
                row
                for row in all_results
                if row["seed"] == seed and row["model"] == model and row["time_mode"] == "no_time"
            )
            deltas["delta_mse"].append(time_row["mse"] - no_time_row["mse"])
            deltas["delta_cosine"].append(time_row["cosine"] - no_time_row["cosine"])
            deltas["delta_accuracy_cos_0_9"].append(
                time_row["accuracy_cos_0_9"] - no_time_row["accuracy_cos_0_9"]
            )
        comparisons[model] = {}
        for name, values in deltas.items():
            mean, std = mean_std(values)
            comparisons[model][name] = {"values": values, "mean": mean, "std": std}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "multiseed_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate)

    payload = {"aggregate": aggregate, "time_ablation": comparisons, "raw_results": all_results}
    with (args.output_dir / "multiseed_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    lines = [
        "Experiment 01 multi-seed analysis",
        "=================================",
        f"total_runs: {len(all_results)}",
        "",
        "model time_mode n_seeds mse_mean±std cosine_mean±std acc@0.9_mean±std",
    ]
    for row in aggregate:
        lines.append(
            f"{row['model']:>4} {row['time_mode']:>7} {row['n_seeds']:>7} "
            f"{row['mse_mean']:.5f}±{row['mse_std']:.5f} "
            f"{row['cosine_mean']:.4f}±{row['cosine_std']:.4f} "
            f"{row['accuracy_cos_0_9_mean']:.4f}±{row['accuracy_cos_0_9_std']:.4f}"
        )
    lines.extend(["", "Paired time ablation (time - no_time):", "model delta_mse_mean±std delta_cosine_mean±std delta_acc_mean±std"])
    for model, comparison in comparisons.items():
        lines.append(
            f"{model:>4} "
            f"{comparison['delta_mse']['mean']:+.5f}±{comparison['delta_mse']['std']:.5f} "
            f"{comparison['delta_cosine']['mean']:+.4f}±{comparison['delta_cosine']['std']:.4f} "
            f"{comparison['delta_accuracy_cos_0_9']['mean']:+.4f}±{comparison['delta_accuracy_cos_0_9']['std']:.4f}"
        )
    text = "\n".join(lines) + "\n"
    (args.output_dir / "multiseed_analysis.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
