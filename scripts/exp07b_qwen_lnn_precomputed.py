from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from exp07_qwen_lnn import (
    Config,
    MultiBankMemory,
    RoutedMultiBankMemory,
    build_memory,
    save_history,
    state_dim,
)


class KVFileDataset:
    def __init__(self, root: str, device: torch.device) -> None:
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        self.device = device
        self.arrays = {
            split: {
                "kv": np.load(self.root / f"{split}_kv.npy", mmap_mode="r"),
                "query": np.load(self.root / f"{split}_query.npy", mmap_mode="r"),
                "targets": np.load(self.root / f"{split}_targets.npy", mmap_mode="r"),
            }
            for split in ["train", "eval"]
        }

    def batch(self, split: str, indices: torch.Tensor):
        arrays = self.arrays[split]
        cpu_indices = indices.cpu().numpy()
        kv = torch.from_numpy(np.asarray(arrays["kv"][cpu_indices], dtype=np.float32)).to(self.device)
        query = torch.from_numpy(np.asarray(arrays["query"][cpu_indices], dtype=np.float32)).to(self.device)
        targets = torch.from_numpy(np.asarray(arrays["targets"][cpu_indices], dtype=np.int64)).to(self.device)
        b, t, _ = kv.shape
        per_layer = self.meta["kv_dim"] // self.meta["num_layers"]
        half = per_layer // 2
        kv_view = kv.view(b, t, self.meta["num_layers"], 2, half)
        keys = kv_view[:, :, :, 0, :].reshape(b, t, -1)
        return {"kv": kv, "keys": keys, "query": query, "targets": targets}


@torch.no_grad()
def evaluate(cfg: Config, dataset: KVFileDataset, memory, batch_size: int) -> dict:
    memory.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    count = dataset.meta["eval_samples"]
    for start in range(0, count, batch_size):
        size = min(batch_size, count - start)
        indices = torch.arange(start, start + size)
        batch = dataset.batch("eval", indices)
        if isinstance(memory, RoutedMultiBankMemory):
            logits = memory(batch["kv"], batch["keys"], batch["query"])
        else:
            logits = memory(batch["kv"], batch["query"])
        total_loss += F.cross_entropy(logits, batch["targets"], reduction="sum").item()
        correct += int((logits.argmax(dim=-1) == batch["targets"]).sum())
        total += size
    return {"loss": total_loss / total, "accuracy": correct / total}


def train(cfg: Config, dataset: KVFileDataset, name: str):
    torch.manual_seed(cfg.seed + 1000)
    memory = build_memory(
        cfg,
        dataset.meta["kv_dim"],
        dataset.meta["key_dim"],
        dataset.meta["query_dim"],
        name,
    ).cuda()
    optimizer = torch.optim.AdamW(
        memory.parameters(), lr=cfg.memory_lr, weight_decay=cfg.weight_decay
    )
    generator = torch.Generator(device="cuda").manual_seed(cfg.seed + 1002)
    history = []
    memory.train()
    for step in range(1, cfg.memory_steps + 1):
        indices = torch.randint(
            dataset.meta["train_samples"],
            (cfg.batch_size,),
            generator=generator,
            device="cuda",
        )
        batch = dataset.batch("train", indices)
        if isinstance(memory, RoutedMultiBankMemory):
            logits, aux = memory(
                batch["kv"], batch["keys"], batch["query"], return_aux=True
            )
            loss = F.cross_entropy(logits, batch["targets"]) + cfg.balance_weight * aux["balance_loss"]
        else:
            logits = memory(batch["kv"], batch["query"])
            loss = F.cross_entropy(logits, batch["targets"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(memory.parameters(), cfg.grad_clip)
        optimizer.step()
        if step == 1 or step % cfg.log_every == 0:
            accuracy = float((logits.argmax(dim=-1) == batch["targets"]).float().mean())
            history.append({"step": step, "train_loss": loss.item(), "train_accuracy": accuracy})
            print(f"[{name}] step={step:04d} loss={loss.item():.4f} acc={accuracy:.4f}", flush=True)
        if step % cfg.eval_every == 0 or step == cfg.memory_steps:
            metrics = evaluate(cfg, dataset, memory, cfg.eval_batch_size)
            history.append({"step": step, "eval_loss": metrics["loss"], "eval_accuracy": metrics["accuracy"]})
            print(f"[{name}] eval step={step:04d} {metrics}", flush=True)
            memory.train()
    return memory, evaluate(cfg, dataset, memory, cfg.eval_batch_size), history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/qwen_kv16")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--memory-steps", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    args = parser.parse_args()

    cfg = Config()
    for field in ["seed", "batch_size", "eval_batch_size", "memory_steps", "log_every", "eval_every"]:
        value = getattr(args, field)
        if value is not None:
            setattr(cfg, field, value)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = KVFileDataset(args.data_dir, torch.device("cuda"))
    print(f"config={cfg}", flush=True)
    print(f"data={dataset.meta}", flush=True)
    started = time.time()
    summaries = {}
    for name in [x.strip() for x in args.models.split(",") if x.strip()]:
        memory, metrics, history = train(cfg, dataset, name)
        dim = state_dim(memory)
        metrics = dict(metrics)
        metrics["params"] = float(sum(p.numel() for p in memory.parameters()))
        metrics["state_dim"] = int(dim)
        metrics["state_bytes"] = int(dim * 4)
        summaries[name] = metrics
        save_history(output_dir / f"{name}_history.csv", history)
        torch.save(memory.state_dict(), output_dir / f"{name}.pt")
        (output_dir / f"{name}_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"finished={name}: {metrics}", flush=True)
    result = {
        "config": cfg.__dict__,
        "data": dataset.meta,
        "teacher": {"accuracy": dataset.meta["teacher_accuracy"]},
        "memory": summaries,
        "raw_kv_bytes": dataset.meta["prefix_len"] * dataset.meta["kv_dim"] * 2,
        "seconds": time.time() - started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"all_done={(output_dir / 'summary.json').resolve()}", flush=True)


if __name__ == "__main__":
    main()
