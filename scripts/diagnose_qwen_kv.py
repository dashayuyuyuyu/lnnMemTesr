from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp07_qwen_lnn import Config
from exp07b_qwen_lnn_precomputed import KVFileDataset


class AttentionMemory(nn.Module):
    def __init__(self, meta: dict, dim: int = 128) -> None:
        super().__init__()
        self.key_encoder = nn.Linear(meta["key_dim"], 64)
        self.query_encoder = nn.Linear(meta["query_dim"], 64)
        self.value_encoder = nn.Linear(meta["kv_dim"], dim)
        self.readout = nn.Linear(dim + meta["query_dim"], 8)

    def forward(self, kv, keys, query):
        kv = F.layer_norm(kv, (kv.shape[-1],))
        keys = F.layer_norm(keys, (keys.shape[-1],))
        query = F.layer_norm(query, (query.shape[-1],))
        scores = torch.matmul(self.key_encoder(keys), self.query_encoder(query).unsqueeze(-1)).squeeze(-1)
        weights = torch.softmax(scores / 8.0, dim=1).unsqueeze(-1)
        values = self.value_encoder(kv)
        state = (weights * values).sum(dim=1)
        return self.readout(torch.cat((state, query), dim=-1))


class MeanMemory(nn.Module):
    def __init__(self, meta: dict, dim: int = 128) -> None:
        super().__init__()
        self.value_encoder = nn.Linear(meta["kv_dim"], dim)
        self.readout = nn.Linear(dim + meta["query_dim"], 8)

    def forward(self, kv, keys, query):
        kv = F.layer_norm(kv, (kv.shape[-1],))
        query = F.layer_norm(query, (query.shape[-1],))
        state = self.value_encoder(kv.mean(dim=1))
        return self.readout(torch.cat((state, query), dim=-1))


@torch.no_grad()
def evaluate(dataset, model, batch_size):
    model.eval()
    correct = 0
    total = 0
    loss = 0.0
    count = dataset.meta["eval_samples"]
    for start in range(0, count, batch_size):
        size = min(batch_size, count - start)
        batch = dataset.batch("eval", torch.arange(start, start + size))
        logits = model(batch["kv"], batch["keys"], batch["query"])
        loss += F.cross_entropy(logits, batch["targets"], reduction="sum").item()
        correct += int((logits.argmax(dim=-1) == batch["targets"]).sum())
        total += size
    return {"accuracy": correct / total, "loss": loss / total}


def train(dataset, name, cfg):
    torch.manual_seed(cfg.seed + 2000)
    model = (AttentionMemory(dataset.meta) if name == "attention" else MeanMemory(dataset.meta)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.memory_lr, weight_decay=cfg.weight_decay)
    generator = torch.Generator(device="cuda").manual_seed(cfg.seed + 2001)
    for step in range(1, cfg.memory_steps + 1):
        indices = torch.randint(dataset.meta["train_samples"], (cfg.batch_size,), generator=generator, device="cuda")
        batch = dataset.batch("train", indices)
        logits = model(batch["kv"], batch["keys"], batch["query"])
        loss = F.cross_entropy(logits, batch["targets"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if step == 1 or step % 500 == 0:
            acc = float((logits.argmax(dim=-1) == batch["targets"]).float().mean())
            print(f"[{name}] step={step:04d} loss={loss.item():.4f} acc={acc:.4f}", flush=True)
        if step % 1000 == 0 or step == cfg.memory_steps:
            print(f"[{name}] eval={evaluate(dataset, model, cfg.eval_batch_size)}", flush=True)
    return evaluate(dataset, model, cfg.eval_batch_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/qwen_kv16")
    parser.add_argument("--output-dir", default="results/exp07c_qwen_diagnostic")
    parser.add_argument("--memory-steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    args = parser.parse_args()
    cfg = Config(memory_steps=args.memory_steps, batch_size=args.batch_size, eval_batch_size=args.eval_batch_size)
    dataset = KVFileDataset(args.data_dir, torch.device("cuda"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    results = {}
    for name in ["mean", "attention"]:
        results[name] = train(dataset, name, cfg)
        print(f"finished={name}: {results[name]}", flush=True)
    summary = {"teacher_accuracy": dataset.meta["teacher_accuracy"], "memory": results, "seconds": time.time() - started}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"all_done={(output_dir / 'summary.json').resolve()}", flush=True)


if __name__ == "__main__":
    main()
