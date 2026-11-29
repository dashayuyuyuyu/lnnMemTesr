from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    seed: int = 20261128
    device: str = "cuda"
    steps: int = 4000
    batch_size: int = 256
    eval_batch_size: int = 512
    eval_samples: int = 4096
    vocab_size: int = 32
    key_start: int = 1
    key_end: int = 9
    value_start: int = 9
    value_end: int = 17
    query_token: int = 17
    num_pairs: int = 4
    num_keys: int = 8
    num_values: int = 8
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 128
    transformer_lr: float = 1e-3
    memory_lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    hidden_dim: int = 128
    memory_steps: int = 4000
    log_every: int = 250
    eval_every: int = 500
    output_dir: str = "results/exp02_kv_lnn"


def make_batch(
    cfg: Config,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> Dict[str, torch.Tensor]:
    key_ids = torch.rand(
        batch_size,
        cfg.key_end - cfg.key_start,
        device=device,
        generator=generator,
    ).argsort(dim=1)[:, : cfg.num_pairs] + cfg.key_start

    value_ids = torch.randint(
        cfg.value_start,
        cfg.value_end,
        (batch_size, cfg.num_pairs),
        device=device,
        generator=generator,
    )
    query_slot = torch.randint(
        0, cfg.num_pairs, (batch_size,), device=device, generator=generator
    )
    query_keys = key_ids.gather(1, query_slot.unsqueeze(1)).squeeze(1)
    targets = value_ids.gather(1, query_slot.unsqueeze(1)).squeeze(1)

    tokens = torch.empty(
        batch_size,
        cfg.num_pairs * 2 + 2,
        dtype=torch.long,
        device=device,
    )
    tokens[:, 0 : cfg.num_pairs * 2 : 2] = key_ids
    tokens[:, 1 : cfg.num_pairs * 2 : 2] = value_ids
    tokens[:, -2] = cfg.query_token
    tokens[:, -1] = query_keys
    return {
        "tokens": tokens,
        "targets": targets,
        "query_keys": query_keys,
        "key_ids": key_ids,
        "value_ids": value_ids,
        "query_slot": query_slot,
    }


class KVAttention(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(
        self, x: torch.Tensor, causal_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.out_proj(out), k, v


class KVTransformerBlock(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = KVAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.dim_feedforward),
            nn.GELU(),
            nn.Linear(cfg.dim_feedforward, cfg.d_model),
        )

    def forward(
        self, x: torch.Tensor, causal_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.norm1(x)
        attn_out, k, v = self.attn(h, causal_mask)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, k, v


class TinyKVTransformer(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.num_pairs * 2 + 2, cfg.d_model)
        self.blocks = nn.ModuleList([KVTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, tokens: torch.Tensor, return_kv: bool = False):
        b, t = tokens.shape
        positions = torch.arange(t, device=tokens.device).unsqueeze(0)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        causal_mask = torch.triu(
            torch.ones(t, t, dtype=torch.bool, device=tokens.device), diagonal=1
        ).unsqueeze(0).unsqueeze(0)
        all_kv: List[torch.Tensor] = []
        for block in self.blocks:
            x, k, v = block(x, causal_mask)
            if return_kv:
                all_kv.append(k.transpose(1, 2).reshape(b, t, -1))
                all_kv.append(v.transpose(1, 2).reshape(b, t, -1))
        x = self.final_norm(x)
        logits = self.lm_head(x[:, -1])
        if return_kv:
            kv = torch.cat(all_kv, dim=-1)
            return logits, kv
        return logits


class GruMemory(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.cell = nn.GRUCell(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        return self.cell(x, h)


class SSMMemory(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.decay_logits = nn.Linear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        decay = torch.sigmoid(self.decay_logits(x))
        candidate = torch.tanh(self.input_proj(x))
        return decay * h + (1.0 - decay) * candidate


class CFCMemory(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.state_proj = nn.Linear(hidden_dim, hidden_dim)
        self.tau_base = nn.Parameter(torch.zeros(hidden_dim))
        self.tau_input = nn.Linear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        tau = F.softplus(self.tau_base.unsqueeze(0) + self.tau_input(x)) + 0.05
        decay = torch.exp(-dt.unsqueeze(-1) * tau)
        candidate = torch.tanh(self.input_proj(x) + self.state_proj(h))
        return decay * h + (1.0 - decay) * candidate


class KVDatabaseMemory(nn.Module):
    def __init__(self, cfg: Config, kv_dim: int, model_type: str, use_time: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.model_type = model_type
        self.use_time = use_time
        self.input_proj = nn.Linear(kv_dim, cfg.hidden_dim)
        if model_type == "gru":
            self.cell = GruMemory(cfg.hidden_dim, cfg.hidden_dim)
        elif model_type == "ssm":
            self.cell = SSMMemory(cfg.hidden_dim, cfg.hidden_dim)
        elif model_type == "cfc":
            self.cell = CFCMemory(cfg.hidden_dim, cfg.hidden_dim)
        else:
            raise ValueError(model_type)
        self.query_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.readout = nn.Linear(cfg.hidden_dim + cfg.d_model, cfg.vocab_size)

    def forward(
        self,
        kv: torch.Tensor,
        query_keys: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_proj(kv)
        h = torch.zeros(x.shape[0], self.cfg.hidden_dim, device=x.device)
        for pos in range(x.shape[1]):
            step_dt = dt[:, pos] if self.use_time else torch.ones_like(dt[:, pos])
            h = self.cell(x[:, pos], h, step_dt)
        query = self.query_embedding(query_keys)
        return self.readout(torch.cat((h, query), dim=-1))


class FlattenKVBaseline(nn.Module):
    def __init__(self, cfg: Config, kv_dim: int, seq_len: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.seq_len = seq_len
        self.query_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.net = nn.Sequential(
            nn.Linear(kv_dim * seq_len + cfg.d_model, 256),
            nn.GELU(),
            nn.Linear(256, cfg.vocab_size),
        )

    def forward(self, kv: torch.Tensor, query_keys: torch.Tensor) -> torch.Tensor:
        query = self.query_embedding(query_keys)
        return self.net(torch.cat((kv.flatten(1), query), dim=-1))


def train_transformer(cfg: Config, device: torch.device) -> TinyKVTransformer:
    torch.manual_seed(cfg.seed)
    model = TinyKVTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.transformer_lr, weight_decay=cfg.weight_decay
    )
    generator = torch.Generator(device=device).manual_seed(cfg.seed + 101)
    model.train()
    for step in range(1, cfg.steps + 1):
        batch = make_batch(cfg, cfg.batch_size, device, generator)
        logits = model(batch["tokens"])
        loss = F.cross_entropy(logits, batch["targets"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if step == 1 or step % cfg.log_every == 0:
            acc = (logits.argmax(dim=-1) == batch["targets"]).float().mean().item()
            print(f"[transformer] step={step:04d} loss={loss.item():.4f} acc={acc:.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def extract_kv(
    cfg: Config,
    transformer: TinyKVTransformer,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> Dict[str, torch.Tensor]:
    batch = make_batch(cfg, batch_size, device, generator)
    logits, kv = transformer(batch["tokens"], return_kv=True)
    batch["kv"] = kv
    batch["transformer_logits"] = logits
    return batch


@torch.no_grad()
def evaluate_memory(
    cfg: Config,
    transformer: TinyKVTransformer,
    memory: nn.Module,
    device: torch.device,
    seed: int,
    use_time: bool,
) -> Dict[str, float]:
    memory.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    done = 0
    while done < cfg.eval_samples:
        b = min(cfg.eval_batch_size, cfg.eval_samples - done)
        batch = extract_kv(cfg, transformer, b, device, generator)
        if isinstance(memory, FlattenKVBaseline):
            logits = memory(batch["kv"], batch["query_keys"])
        else:
            seq_len = batch["kv"].shape[1]
            dt = torch.exp(
                torch.empty(b, seq_len, device=device).uniform_(
                    math.log(0.01), math.log(100.0), generator=generator
                )
            )
            logits = memory(batch["kv"], batch["query_keys"], dt)
        loss = F.cross_entropy(logits, batch["targets"], reduction="sum")
        total_loss += loss.item()
        total_correct += (logits.argmax(dim=-1) == batch["targets"]).sum().item()
        total_count += b
        done += b
    return {
        "loss": total_loss / total_count,
        "accuracy": total_correct / total_count,
    }


def train_memory(
    cfg: Config,
    transformer: TinyKVTransformer,
    model_type: str,
    use_time: bool,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, float]]:
    torch.manual_seed(cfg.seed + 1000 + (1 if use_time else 0))
    seq_len = cfg.num_pairs * 2 + 2
    kv_dim = cfg.n_layers * 2 * cfg.d_model
    if model_type == "flatten":
        memory = FlattenKVBaseline(cfg, kv_dim, seq_len).to(device)
    else:
        memory = KVDatabaseMemory(cfg, kv_dim, model_type, use_time).to(device)
    optimizer = torch.optim.AdamW(
        memory.parameters(), lr=cfg.memory_lr, weight_decay=cfg.weight_decay
    )
    train_generator = torch.Generator(device=device).manual_seed(cfg.seed + 1001)
    memory.train()
    for step in range(1, cfg.memory_steps + 1):
        batch = extract_kv(cfg, transformer, cfg.batch_size, device, train_generator)
        if isinstance(memory, FlattenKVBaseline):
            logits = memory(batch["kv"], batch["query_keys"])
        else:
            dt = torch.exp(
                torch.empty(
                    batch["kv"].shape[0],
                    batch["kv"].shape[1],
                    device=device,
                ).uniform_(
                    math.log(0.01), math.log(100.0), generator=train_generator
                )
            )
            logits = memory(batch["kv"], batch["query_keys"], dt)
        loss = F.cross_entropy(logits, batch["targets"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(memory.parameters(), cfg.grad_clip)
        optimizer.step()
        if step == 1 or step % cfg.log_every == 0:
            acc = (logits.argmax(dim=-1) == batch["targets"]).float().mean().item()
            print(
                f"[{model_type}{'/time' if use_time and model_type != 'flatten' else ''}] "
                f"step={step:04d} loss={loss.item():.4f} acc={acc:.4f}",
                flush=True,
            )
    metrics = evaluate_memory(
        cfg, transformer, memory, device, seed=cfg.seed + 9999, use_time=use_time
    )
    return memory, metrics


@torch.no_grad()
def evaluate_transformer(
    cfg: Config, transformer: TinyKVTransformer, device: torch.device
) -> Dict[str, float]:
    transformer.eval()
    generator = torch.Generator(device=device).manual_seed(cfg.seed + 8888)
    correct = 0
    total = 0
    done = 0
    while done < cfg.eval_samples:
        b = min(cfg.eval_batch_size, cfg.eval_samples - done)
        batch = make_batch(cfg, b, device, generator)
        logits = transformer(batch["tokens"])
        correct += (logits.argmax(dim=-1) == batch["targets"]).sum().item()
        total += b
        done += b
    return {"accuracy": correct / total}


def save_history_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--memory-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--eval-samples", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--num-pairs", type=int, default=None)
    parser.add_argument("--num-keys", type=int, default=None)
    parser.add_argument("--num-values", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--dim-feedforward", type=int, default=None)
    parser.add_argument("--transformer-lr", type=float, default=None)
    parser.add_argument("--transformer-only", action="store_true")
    parser.add_argument(
        "--models",
        default="flatten,gru,ssm,cfc_no_time,cfc_time",
        help="Comma-separated: flatten,gru,ssm,cfc_no_time,cfc_time",
    )
    parser.add_argument("--skip-transformer", action="store_true")
    args = parser.parse_args()

    cfg = Config()
    if args.steps is not None:
        cfg.steps = args.steps
    if args.memory_steps is not None:
        cfg.memory_steps = args.memory_steps
    if args.seed is not None:
        cfg.seed = args.seed
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.device is not None:
        cfg.device = args.device
    if args.eval_samples is not None:
        cfg.eval_samples = args.eval_samples
    if args.eval_batch_size is not None:
        cfg.eval_batch_size = args.eval_batch_size
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.log_every is not None:
        cfg.log_every = args.log_every
    if args.eval_every is not None:
        cfg.eval_every = args.eval_every
    if args.num_pairs is not None:
        cfg.num_pairs = args.num_pairs
    if args.num_keys is not None:
        cfg.num_keys = args.num_keys
    if args.num_values is not None:
        cfg.num_values = args.num_values
    if args.hidden_dim is not None:
        cfg.hidden_dim = args.hidden_dim
    if args.d_model is not None:
        cfg.d_model = args.d_model
    if args.n_heads is not None:
        cfg.n_heads = args.n_heads
    if args.n_layers is not None:
        cfg.n_layers = args.n_layers
    if args.dim_feedforward is not None:
        cfg.dim_feedforward = args.dim_feedforward
    if args.transformer_lr is not None:
        cfg.transformer_lr = args.transformer_lr
    if cfg.num_keys < cfg.num_pairs:
        raise ValueError("num_keys must be >= num_pairs")
    cfg.key_start = 1
    cfg.key_end = cfg.key_start + cfg.num_keys
    cfg.value_start = cfg.key_end
    cfg.value_end = cfg.value_start + cfg.num_values
    cfg.query_token = cfg.value_end
    cfg.vocab_size = cfg.query_token + 1

    device = torch.device(cfg.device)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"config={asdict(cfg)}", flush=True)
    print(f"output_dir={output_dir.resolve()}", flush=True)

    started = time.time()
    transformer = train_transformer(cfg, device)
    transformer_metrics = evaluate_transformer(cfg, transformer, device)
    print(f"transformer_eval={transformer_metrics}", flush=True)
    torch.save(transformer.state_dict(), output_dir / "transformer.pt")
    if args.transformer_only:
        result = {
            "config": asdict(cfg),
            "transformer": transformer_metrics,
            "seconds": time.time() - started,
        }
        with (output_dir / "transformer_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print(f"all_done={output_dir.resolve()}", flush=True)
        return

    all_specs = {
        "flatten": ("flatten", False),
        "gru": ("gru", False),
        "ssm": ("ssm", False),
        "cfc_no_time": ("cfc", False),
        "cfc_time": ("cfc", True),
    }
    selected = [item.strip() for item in args.models.split(",") if item.strip()]
    unknown = [item for item in selected if item not in all_specs]
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")
    specs = [all_specs[item] for item in selected]
    summaries: Dict[str, Dict[str, float]] = {}
    for model_type, use_time in specs:
        name = f"{model_type}/{'time' if use_time else 'no_time'}"
        memory, metrics = train_memory(
            cfg, transformer, model_type, use_time, device
        )
        param_count = sum(p.numel() for p in memory.parameters())
        metrics = dict(metrics)
        metrics["params"] = float(param_count)
        summaries[name] = metrics
        print(f"finished={name}: {metrics}", flush=True)
        torch.save(memory.state_dict(), output_dir / f"{model_type}_{'time' if use_time else 'no_time'}.pt")
        save_history_csv(output_dir / f"{name.replace('/', '_')}_eval.csv", [metrics])

    result = {
        "config": asdict(cfg),
        "transformer": transformer_metrics,
        "memory": summaries,
        "seconds": time.time() - started,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"all_done={output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
