from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Dict, List


def mean_std(values: List[float]) -> Dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="/mnt/workspace/lnn_memory/results",
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/workspace/lnn_memory/results/exp02_multiseed",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_paths = sorted(results_dir.glob("exp02_seed*/summary.json"))
    if not summary_paths:
        raise SystemExit("No exp02_seed*/summary.json files found")

    runs = []
    for path in summary_paths:
        with path.open(encoding="utf-8") as handle:
            runs.append({"path": str(path), "data": json.load(handle)})

    model_names = sorted(runs[0]["data"]["memory"].keys())
    rows = []
    json_out: Dict[str, object] = {
        "runs": [run["path"] for run in runs],
        "transformer_accuracy": mean_std(
            [run["data"]["transformer"]["accuracy"] for run in runs]
        ),
        "models": {},
    }

    for name in model_names:
        accuracies = [run["data"]["memory"][name]["accuracy"] for run in runs]
        losses = [run["data"]["memory"][name]["loss"] for run in runs]
        params = [run["data"]["memory"][name]["params"] for run in runs]
        acc_stats = mean_std(accuracies)
        loss_stats = mean_std(losses)
        row = {
            "model": name,
            "accuracy_mean": acc_stats["mean"],
            "accuracy_std": acc_stats["std"],
            "loss_mean": loss_stats["mean"],
            "loss_std": loss_stats["std"],
            "params_mean": statistics.mean(params),
        }
        rows.append(row)
        json_out["models"][name] = row

    baseline_name = "gru/no_time"
    if baseline_name in model_names:
        paired = {}
        for name in model_names:
            if name == baseline_name:
                continue
            deltas = [
                run["data"]["memory"][name]["accuracy"]
                - run["data"]["memory"][baseline_name]["accuracy"]
                for run in runs
            ]
            paired[name] = mean_std(deltas)
        json_out["paired_accuracy_delta_vs_gru"] = paired

    csv_path = output_dir / "multiseed_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "multiseed_summary.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(json_out, handle, ensure_ascii=False, indent=2)

    lines = [
        f"runs={len(runs)}",
        "model  accuracy(mean±std)  loss(mean±std)  params",
    ]
    for row in rows:
        lines.append(
            f"{row['model']:<20s} "
            f"{row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f}  "
            f"{row['loss_mean']:.4f}±{row['loss_std']:.4f}  "
            f"{int(row['params_mean'])}"
        )
    lines.append("")
    lines.append(
        "transformer_accuracy="
        f"{json_out['transformer_accuracy']['mean']:.4f}"
        f"±{json_out['transformer_accuracy']['std']:.4f}"
    )
    text_path = output_dir / "multiseed_analysis.txt"
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"all_done={output_dir}")


if __name__ == "__main__":
    main()
