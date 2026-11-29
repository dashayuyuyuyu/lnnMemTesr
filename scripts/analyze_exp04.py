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
    parser.add_argument("--results-dir", default="/mnt/workspace/lnn_memory/results")
    parser.add_argument("--pattern", default="exp04_*seed*/summary.json")
    parser.add_argument(
        "--output-dir",
        default="/mnt/workspace/lnn_memory/results/exp04_multiseed",
    )
    args = parser.parse_args()

    paths = sorted(Path(args.results_dir).glob(args.pattern))
    if not paths:
        raise SystemExit(f"No summaries matched: {args.pattern}")
    runs = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            runs.append(json.load(handle))

    model_order = ["single128", "multi128x4", "routed128x4", "single512"]
    rows = []
    for name in model_order:
        acc = mean_std([run["memory"][name]["accuracy"] for run in runs])
        loss = mean_std([run["memory"][name]["loss"] for run in runs])
        params = statistics.mean([run["memory"][name]["params"] for run in runs])
        state_dim = statistics.mean([run["memory"][name]["state_dim"] for run in runs])
        rows.append(
            {
                "model": name,
                "accuracy_mean": acc["mean"],
                "accuracy_std": acc["std"],
                "loss_mean": loss["mean"],
                "loss_std": loss["std"],
                "params": params,
                "state_dim": state_dim,
                "state_bytes": state_dim * 4,
            }
        )

    paired = {}
    for name in ["multi128x4", "routed128x4", "single512"]:
        deltas = [
            run["memory"][name]["accuracy"] - run["memory"]["single128"]["accuracy"]
            for run in runs
        ]
        paired[name] = mean_std(deltas)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "multibank_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "multibank_summary.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "runs": [str(path) for path in paths],
                "transformer_accuracy": mean_std(
                    [run["transformer"]["accuracy"] for run in runs]
                ),
                "models": rows,
                "paired_accuracy_delta_vs_single128": paired,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    lines = ["model        accuracy(mean±std)  loss(mean±std)  params  state_bytes"]
    for row in rows:
        lines.append(
            f"{row['model']:<12} "
            f"{row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f}  "
            f"{row['loss_mean']:.4f}±{row['loss_std']:.4f}  "
            f"{int(row['params']):>7}  {int(row['state_bytes']):>11}"
        )
    lines.append("")
    for name, stats in paired.items():
        lines.append(
            f"delta[{name} vs single128]="
            f"{stats['mean']:+.4f}±{stats['std']:.4f}"
        )
    text_path = output_dir / "multibank_analysis.txt"
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"all_done={output_dir}")


if __name__ == "__main__":
    main()
