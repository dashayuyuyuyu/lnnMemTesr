from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    steps: int = 3000
    batch_size: int = 128
    eval_batch_size: int = 256
    eval_samples: int = 1024
    seq_len: int = 64
    key_dim: int = 64
    value_dim: int = 16
    hidden_dim: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    p_repeat: float = 0.30
    key_type: str = "onehot"
    seed: int = 20261128
    device: str = "cuda"
    eval_every: int = 250
    log_every: int = 50


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_batch(
    cfg: Config,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    b, t, k_dim, v_dim = batch_size, cfg.seq_len, cfg.key_dim, cfg.value_dim

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=device, generator=generator)

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=device, generator=generator)

    if cfg.key_type == "onehot":
        if k_dim < t:
            raise ValueError("onehot keys require key_dim >= seq_len")
        key_bank = torch.zeros(b, t, k_dim, device=device)
        key_bank[:, torch.arange(t, device=device), torch.arange(t, device=device)] = 1.0
    elif cfg.key_type == "continuous":
        key_bank = randn(b, t, k_dim)
    else:
        raise ValueError(f"Unknown key_type: {cfg.key_type}")
    values = randn(b, t, v_dim)
    key_ids = torch.full((b, t), -1, dtype=torch.long, device=device)
    next_unique = torch.zeros(b, dtype=torch.long, device=device)

    for pos in range(t):
        if pos == 0:
            key_ids[:, pos] = 0
            next_unique.fill_(1)
            continue

        repeat = rand(b) < cfg.p_repeat
        prev_pos = torch.randint(0, pos, (b,), device=device, generator=generator)
        repeated_ids = key_ids.gather(1, prev_pos.unsqueeze(1)).squeeze(1)
        new_ids = next_unique.expand(b).clone()
        key_ids[:, pos] = torch.where(repeat, repeated_ids, new_ids)
        next_unique = next_unique + (~repeat).long()

    keys = key_bank.gather(1, key_ids.unsqueeze(-1).expand(-1, -1, k_dim))

    query_pos = torch.randint(0, t, (b,), device=device, generator=generator)
    query_ids = key_ids.gather(1, query_pos.unsqueeze(1)).squeeze(1)
    query_keys = key_bank.gather(1, query_ids.view(b, 1, 1).expand(-1, 1, k_dim)).squeeze(1)

    occurrence_mask = key_ids == query_ids.unsqueeze(1)
    positions = torch.arange(t, device=device).unsqueeze(0)
    last_idx = (occurrence_mask * positions).max(dim=1).values
    targets = values.gather(1, last_idx.view(b, 1, 1).expand(-1, 1, v_dim)).squeeze(1)

    log_dt = torch.empty(b, t, device=device).uniform_(math.log(0.01), math.log(100.0), generator=generator)
    dt = torch.exp(log_dt)
    query_gap = torch.exp(
        torch.empty(b, device=device).uniform_(math.log(0.01), math.log(1000.0), generator=generator)
    )

    event_times = dt.cumsum(dim=1)
    query_times = event_times[:, -1] + query_gap
    target_times = event_times.gather(1, last_idx.unsqueeze(1)).squeeze(1)
    delays = query_times - target_times

    return {
        "keys": keys,
        "values": values,
        "key_ids": key_ids,
        "dt": dt,
        "query_key": query_keys,
        "query_gap": query_gap,
        "target": targets,
        "delay": delays,
        "last_idx": last_idx,
    }


class EventEncoder(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.key_dim + cfg.value_dim + 2, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
        )

    def forward(self, keys: torch.Tensor, values: torch.Tensor, dt: torch.Tensor, use_time: bool) -> torch.Tensor:
        if use_time:
            time_features = torch.stack((torch.log1p(dt) / 5.0, dt / (1.0 + dt)), dim=-1)
        else:
            time_features = torch.zeros_like(dt).unsqueeze(-1).expand(-1, 2)
        return self.net(torch.cat((keys, values, time_features), dim=-1))


class QueryEncoder(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.key_dim + 1, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
        )

    def forward(self, query_key: torch.Tensor, query_gap: torch.Tensor, use_time: bool) -> torch.Tensor:
        if use_time:
            gap_feature = (torch.log1p(query_gap) / 7.0).unsqueeze(-1)
        else:
            gap_feature = torch.zeros_like(query_gap).unsqueeze(-1)
        return self.net(torch.cat((query_key, gap_feature), dim=-1))


class GruCell(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.cell = nn.GRUCell(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        return self.cell(x, h)


class DiagonalSSMCell(nn.Module):
    """Input-gated diagonal state-space cell with a nonlinear emission."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.input_proj = nn.Linear(hidden_dim, hidden_dim)
        self.decay_logits = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        decay = torch.sigmoid(self.decay_logits(x))
        candidate = torch.tanh(self.input_proj(x))
        return decay * h + (1.0 - decay) * candidate


class CfCCell(nn.Module):
    """Compact closed-form continuous-time cell with input-dependent time constants."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.input_proj = nn.Linear(hidden_dim, hidden_dim)
        self.state_proj = nn.Linear(hidden_dim, hidden_dim)
        self.tau_base = nn.Parameter(torch.zeros(hidden_dim))
        self.tau_input = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        tau = F.softplus(self.tau_base.unsqueeze(0) + self.tau_input(x)) + 0.05
        decay = torch.exp(-dt.unsqueeze(-1) * tau)
        candidate = torch.tanh(self.input_proj(x) + self.state_proj(h))
        return decay * h + (1.0 - decay) * candidate


class TemporalMemory(nn.Module):
    def __init__(self, cfg: Config, model_type: str, use_time: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.model_type = model_type
        self.use_time = use_time
        self.event_encoder = EventEncoder(cfg)
        self.query_encoder = QueryEncoder(cfg)

        if model_type == "gru":
            self.cell = GruCell(cfg.hidden_dim)
        elif model_type == "ssm":
            self.cell = DiagonalSSMCell(cfg.hidden_dim)
        elif model_type == "cfc":
            self.cell = CfCCell(cfg.hidden_dim)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        self.readout = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.value_dim),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        b = batch["keys"].shape[0]
        h = torch.zeros(b, self.cfg.hidden_dim, device=batch["keys"].device)

        for pos in range(self.cfg.seq_len):
            x = self.event_encoder(
                batch["keys"][:, pos],
                batch["values"][:, pos],
                batch["dt"][:, pos],
                self.use_time,
            )
            dt = batch["dt"][:, pos] if self.use_time else torch.ones_like(batch["dt"][:, pos])
            h = self.cell(x, h, dt)

        query = self.query_encoder(batch["query_key"], batch["query_gap"], self.use_time)
        return self.readout(torch.cat((h, query), dim=-1))


@torch.no_grad()
def evaluate(
    cfg: Config,
    model: TemporalMemory,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    all_mse: list[torch.Tensor] = []
    all_cosine: list[torch.Tensor] = []
    all_delay: list[torch.Tensor] = []

    for start in range(0, cfg.eval_samples, cfg.eval_batch_size):
        size = min(cfg.eval_batch_size, cfg.eval_samples - start)
        batch = sample_batch(cfg, size, device, generator)
        pred = model(batch)
        target = batch["target"]
        mse = F.mse_loss(pred, target, reduction="none").mean(dim=-1)
        cosine = F.cosine_similarity(pred, target, dim=-1)
        all_mse.append(mse)
        all_cosine.append(cosine)
        all_delay.append(batch["delay"])

    mse = torch.cat(all_mse)
    cosine = torch.cat(all_cosine)
    delay = torch.cat(all_delay)

    result: dict[str, Any] = {
        "mse": mse.mean().item(),
        "cosine": cosine.mean().item(),
        "accuracy_cos_0_9": (cosine >= 0.9).float().mean().item(),
        "accuracy_cos_0_8": (cosine >= 0.8).float().mean().item(),
        "median_delay": delay.median().item(),
    }

    edges = [0.0, 1.0, 10.0, 100.0, 1000.0, float("inf")]
    names = ["0-1", "1-10", "10-100", "100-1k", "1k+"]
    by_delay: dict[str, Any] = {}
    for low, high, name in zip(edges[:-1], edges[1:], names):
        mask = (delay >= low) & (delay < high)
        count = int(mask.sum().item())
        if count == 0:
            by_delay[name] = {"count": 0}
            continue
        by_delay[name] = {
            "count": count,
            "mse": mse[mask].mean().item(),
            "cosine": cosine[mask].mean().item(),
            "accuracy_cos_0_9": (cosine[mask] >= 0.9).float().mean().item(),
        }
    result["by_delay"] = by_delay
    model.train()
    return result


def save_history(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    fieldnames = sorted({key for row in history for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train_one(cfg: Config, model_type: str, use_time: bool, output_dir: Path, device: torch.device) -> dict[str, Any]:
    tag = f"{model_type}_{'time' if use_time else 'no_time'}"
    set_seed(cfg.seed)
    model = TemporalMemory(cfg, model_type, use_time).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    param_count = sum(parameter.numel() for parameter in model.parameters())
    train_generator = torch.Generator(device=device).manual_seed(cfg.seed + 1)

    history: list[dict[str, Any]] = []
    best_mse = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    started = time.perf_counter()

    model.train()
    for step in range(1, cfg.steps + 1):
        batch = sample_batch(cfg, cfg.batch_size, device, generator=train_generator)
        pred = model(batch)
        loss = F.mse_loss(pred, batch["target"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        if step % cfg.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - started
            print(
                f"[{tag}] step={step:04d}/{cfg.steps} loss={loss.item():.5f} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

        if step % cfg.eval_every == 0 or step == cfg.steps:
            metrics = evaluate(cfg, model, device, seed=cfg.seed + 10_000)
            row = {"step": step, "train_loss": loss.item(), **metrics}
            history.append(row)
            print(
                f"[{tag}] eval step={step:04d} mse={metrics['mse']:.5f} "
                f"cos={metrics['cosine']:.4f} acc@0.9={metrics['accuracy_cos_0_9']:.4f}",
                flush=True,
            )
            if metrics["mse"] < best_mse:
                best_mse = metrics["mse"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    final_metrics = evaluate(cfg, model, device, seed=cfg.seed + 20_000)
    elapsed = time.perf_counter() - started
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(cfg),
            "model_type": model_type,
            "use_time": use_time,
            "state_dict": model.state_dict(),
            "final_metrics": final_metrics,
        },
        checkpoint_dir / f"{tag}.pt",
    )
    save_history(output_dir / f"history_{tag}.csv", history)

    return {
        "model": model_type,
        "time_mode": "time" if use_time else "no_time",
        "params": param_count,
        "steps": cfg.steps,
        "seconds": elapsed,
        **final_metrics,
    }


def write_summary(output_dir: Path, results: list[dict[str, Any]], cfg: Config) -> None:
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"config": asdict(cfg), "results": results}, handle, ensure_ascii=False, indent=2)

    rows: list[dict[str, Any]] = []
    for result in results:
        row = {
            "model": result["model"],
            "time_mode": result["time_mode"],
            "params": result["params"],
            "steps": result["steps"],
            "seconds": round(result["seconds"], 2),
            "mse": result["mse"],
            "cosine": result["cosine"],
            "accuracy_cos_0_9": result["accuracy_cos_0_9"],
            "accuracy_cos_0_8": result["accuracy_cos_0_8"],
            "median_delay": result["median_delay"],
        }
        for name, metrics in result["by_delay"].items():
            row[f"{name}_count"] = metrics.get("count", 0)
            row[f"{name}_mse"] = metrics.get("mse", "")
            row[f"{name}_cosine"] = metrics.get("cosine", "")
            row[f"{name}_acc"] = metrics.get("accuracy_cos_0_9", "")
        rows.append(row)

    fieldnames = list(rows[0].keys()) if rows else ["model"]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 01: temporal associative memory")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--eval-samples", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--key-dim", type=int, default=64)
    parser.add_argument("--value-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--p-repeat", type=float, default=0.30)
    parser.add_argument("--key-type", choices=["onehot", "continuous"], default="onehot")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--models", nargs="+", choices=["gru", "ssm", "cfc"], default=["gru", "ssm", "cfc"])
    parser.add_argument("--time-modes", nargs="+", choices=["time", "no_time"], default=["time", "no_time"])
    parser.add_argument("--output-dir", default="results/exp01")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        steps=args.steps,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        eval_samples=args.eval_samples,
        seq_len=args.seq_len,
        key_dim=args.key_dim,
        value_dim=args.value_dim,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        p_repeat=args.p_repeat,
        key_type=args.key_type,
        seed=args.seed,
        device=args.device,
        eval_every=args.eval_every,
        log_every=args.log_every,
    )
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    torch.set_float32_matmul_precision("high")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"config={asdict(cfg)}", flush=True)
    print(f"output_dir={output_dir.resolve()}", flush=True)

    results: list[dict[str, Any]] = []
    for model_type in args.models:
        for time_mode in args.time_modes:
            result = train_one(cfg, model_type, time_mode == "time", output_dir, device)
            results.append(result)
            write_summary(output_dir, results, cfg)
            print(f"finished={model_type}/{time_mode}: {json.dumps(result, ensure_ascii=False)}", flush=True)

    print(f"all_done={output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
