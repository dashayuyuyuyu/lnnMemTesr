from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path("/mnt/workspace/lnn_memory")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    logs_dir = ROOT / "logs"
    results_dir = ROOT / "results"
    kept = []
    removed = []
    for log in sorted(logs_dir.glob("*.log")):
        result_dir = results_dir / log.stem
        if result_dir.exists() and log.stat().st_size > 0:
            kept.append(log.name)
            continue
        if args.apply:
            log.unlink()
        removed.append(log.name)

    print(f"mode={'apply' if args.apply else 'dry-run'}")
    print(f"kept={len(kept)}")
    print(f"removed={len(removed)}")
    for name in removed:
        print(f"remove {name}")


if __name__ == "__main__":
    main()
