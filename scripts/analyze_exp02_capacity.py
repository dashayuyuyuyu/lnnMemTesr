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


def load_runs(paths: List[Path]) -> List[dict]:
    runs = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            runs.append(json.load(handle))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="/mnt/workspace/lnn_memory/results")
    parser.add_argument(
        "--output-dir",
        default="/mnt/workspace/lnn_memory/results/exp02_capacity_multiseed",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = {
        4: sorted(results_dir.glob("exp02_seed*/summary.json")),
        16: sorted(results_dir.glob("exp02_capacity16_seed*/summary.json")),
        64: sorted(results_dir.glob("exp02_capacity64_seed*/summary.json")),
    }
    groups = {pairs: paths for pairs, paths in groups.items() if len(paths) == 3}
    if not groups:
        raise SystemExit("No complete 3-seed capacity groups found")

    rows = []
    transformer_acc = {}
    for pairs, paths in groups.items():
        runs = load_runs(paths)
        transformer_acc[pairs] = mean_std([run["transformer"]["accuracy"] for run in runs])
        cfg = runs[0]["config"]
        seq_len = pairs * 2 + 2
        kv_dim = cfg["n_layers"] * 2 * cfg["d_model"]
        raw_kv_bytes = seq_len * kv_dim * 4
        state_bytes = cfg["hidden_dim"] * 4
        for model in ["flatten/no_time", "gru/no_time", "ssm/no_time", "cfc/no_time"]:
            acc = mean_std([run["memory"][model]["accuracy"] for run in runs])
            loss = mean_std([run["memory"][model]["loss"] for run in runs])
            params = statistics.mean([run["memory"][model]["params"] for run in runs])
            rows.append(
                {
                    "num_pairs": pairs,
                    "model": model,
                    "accuracy_mean": acc["mean"],
                    "accuracy_std": acc["std"],
                    "loss_mean": loss["mean"],
                    "loss_std": loss["std"],
                    "params": params,
                    "raw_kv_bytes": raw_kv_bytes,
                    "state_bytes": state_bytes,
                    "state_compression_ratio": raw_kv_bytes / state_bytes,
                }
            )

    csv_path = output_dir / "capacity_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "capacity_summary.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "transformer_accuracy": transformer_acc,
                "rows": rows,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    lines = [
        "pairs model              accuracy(mean±std)  loss(mean±std)  compression",
    ]
    for row in rows:
        lines.append(
            f"{row['num_pairs']:>5} {row['model']:<18} "
            f"{row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f}  "
            f"{row['loss_mean']:.4f}±{row['loss_std']:.4f}  "
            f"{row['state_compression_ratio']:.1f}x"
        )
    lines.append("")
    for pairs, stats in transformer_acc.items():
        lines.append(
            f"transformer_accuracy[{pairs}]={stats['mean']:.4f}±{stats['std']:.4f}"
        )
    text_path = output_dir / "capacity_analysis.txt"
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"all_done={output_dir}")


if __name__ == "__main__":
    main()
