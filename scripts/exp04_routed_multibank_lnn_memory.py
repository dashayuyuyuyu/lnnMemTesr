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
    steps: int = 6000
    memory_steps: int = 4000
    batch_size: int = 256
    eval_batch_size: int = 512
    eval_samples: int = 2048
    num_pairs: int = 32
    num_keys: int = 32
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
    num_banks: int = 4
    router_dim: int = 64
    route_topk: int = 2
    balance_weight: float = 0.01
    log_every: int = 250
    eval_every: int = 500
    output_dir: str = "results/exp03_multibank"


def make_batch(
    cfg: Config,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> Dict[str, torch.Tensor]:
    key_ids = torch.rand(
        batch_size,
        cfg.num_keys,
        device=device,
        generator=generator,
    ).argsort(dim=1)[:, : cfg.num_pairs]

    value_ids = torch.randint(
        0,
        cfg.num_values,
        (batch_size, cfg.num_pairs),
        device=device,
        generator=generator,
    )
    query_slot = torch.randint(
        0,
        cfg.num_pairs,
        (batch_size,),
        device=device,
        generator=generator,
    )
    query_slots = query_slot.unsqueeze(1)
    query_keys = key_ids.gather(1, query_slots).squeeze(1)
    targets = value_ids.gather(1, query_slots).squeeze(1)

    key_offset = 1
    value_offset = key_offset + cfg.num_keys
    query_token = value_offset + cfg.num_values

    tokens = torch.empty(
        batch_size,
        cfg.num_pairs * 2 + 2,
        dtype=torch.long,
        device=device,
    )
    tokens[:, 0 : cfg.num_pairs * 2 : 2] = key_ids + key_offset
    tokens[:, 1 : cfg.num_pairs * 2 : 2] = value_ids + value_offset
    tokens[:, -2] = query_token
    tokens[:, -1] = query_keys + key_offset
    return {
        "tokens": tokens,
        "targets": targets,
        "query_keys": query_keys + key_offset,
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
            return logits, torch.cat(all_kv, dim=-1)
        return logits


class CFCCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.state_proj = nn.Linear(hidden_dim, hidden_dim)
        self.tau_base = nn.Parameter(torch.zeros(hidden_dim))
        self.tau_input = nn.Linear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        tau = F.softplus(self.tau_base.unsqueeze(0) + self.tau_input(x)) + 0.05
        decay = torch.exp(-tau)
        candidate = torch.tanh(self.input_proj(x) + self.state_proj(h))
        return decay * h + (1.0 - decay) * candidate


class SingleBankMemory(nn.Module):
    def __init__(self, cfg: Config, kv_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(kv_dim, hidden_dim)
        self.cell = CFCCell(hidden_dim, hidden_dim)
        self.query_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.readout = nn.Linear(hidden_dim + cfg.d_model, cfg.vocab_size)

    def encode(self, kv: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(kv)
        h = torch.zeros(x.shape[0], self.hidden_dim, device=x.device)
        for pos in range(x.shape[1]):
            h = self.cell(x[:, pos], h)
        return h

    def forward(self, kv: torch.Tensor, query_keys: torch.Tensor) -> torch.Tensor:
        h = self.encode(kv)
        query = self.query_embedding(query_keys)
        return self.readout(torch.cat((h, query), dim=-1))


class MultiBankMemory(nn.Module):
    def __init__(
        self,
        cfg: Config,
        kv_dim: int,
        hidden_dim: int,
        num_banks: int,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_dim = hidden_dim
        self.num_banks = num_banks
        self.banks = nn.ModuleList(
            [SingleBankMemory(cfg, kv_dim, hidden_dim) for _ in range(num_banks)]
        )
        self.query_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.readout = nn.Linear(
            num_banks * hidden_dim + cfg.d_model, cfg.vocab_size
        )

    def forward(self, kv: torch.Tensor, query_keys: torch.Tensor) -> torch.Tensor:
        states = []
        for bank_id, bank in enumerate(self.banks):
            shard = kv[:, bank_id :: self.num_banks]
            states.append(bank.encode(shard))
        query = self.query_embedding(query_keys)
        return self.readout(torch.cat((*states, query), dim=-1))



class RoutedMultiBankMemory(nn.Module):
    def __init__(
        self,
        cfg: Config,
        kv_dim: int,
        hidden_dim: int,
        num_banks: int,
        router_dim: int = 64,
        topk: int = 2,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_dim = hidden_dim
        self.num_banks = num_banks
        self.router_dim = router_dim
        self.topk = min(topk, num_banks)
        self.banks = nn.ModuleList(
            [SingleBankMemory(cfg, kv_dim, hidden_dim) for _ in range(num_banks)]
        )
        self.key_encoder = nn.Linear(cfg.n_layers * cfg.d_model, router_dim)
        self.query_encoder = nn.Linear(cfg.d_model, router_dim)
        self.centroids = nn.Parameter(torch.randn(num_banks, router_dim) * 0.02)
        self.query_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.readout = nn.Linear(
            self.topk * hidden_dim + cfg.d_model, cfg.vocab_size
        )

    def _keys_from_kv(self, kv: torch.Tensor) -> torch.Tensor:
        d = self.cfg.d_model
        parts = [
            kv[..., layer * 2 * d : (layer * 2 + 1) * d]
            for layer in range(self.cfg.n_layers)
        ]
        return torch.cat(parts, dim=-1)

    def _scores(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, dim=-1)
        centroids = F.normalize(self.centroids, dim=-1)
        return torch.matmul(x, centroids.transpose(0, 1))

    def forward(
        self,
        kv: torch.Tensor,
        query_keys: torch.Tensor,
        return_aux: bool = False,
    ):
        keys = self._keys_from_kv(kv)
        key_vectors = self.key_encoder(keys)
        write_scores = self._scores(key_vectors)
        write_values, write_indices = write_scores.topk(self.topk, dim=-1)
        write_weights = torch.softmax(write_values, dim=-1)

        usage = torch.zeros(
            kv.shape[0], self.num_banks, device=kv.device, dtype=kv.dtype
        )
        usage.scatter_add_(
            1,
            write_indices.reshape(kv.shape[0], -1),
            write_weights.reshape(kv.shape[0], -1),
        )
        usage = usage / float(kv.shape[1])
        balance_loss = (
            usage.mean(dim=0) - float(self.topk) / float(self.num_banks)
        ).pow(2).sum()

        states = []
        for bank_id, bank in enumerate(self.banks):
            token_weights = (
                write_weights * (write_indices == bank_id)
            ).sum(dim=-1)
            x = bank.input_proj(kv)
            h = torch.zeros(kv.shape[0], self.hidden_dim, device=kv.device)
            for pos in range(kv.shape[1]):
                h_new = bank.cell(x[:, pos], h)
                w = token_weights[:, pos : pos + 1]
                h = w * h_new + (1.0 - w) * h
            states.append(h)

        query_embedding = self.query_embedding(query_keys)
        query_vectors = self.query_encoder(query_embedding)
        read_scores = self._scores(query_vectors)
        read_values, read_indices = read_scores.topk(self.topk, dim=-1)
        read_weights = torch.softmax(read_values, dim=-1)

        bank_states = torch.stack(states, dim=1)
        selected_states = []
        for slot in range(self.topk):
            index = read_indices[:, slot].view(kv.shape[0], 1, 1)
            index = index.expand(-1, 1, self.hidden_dim)
            state = bank_states.gather(1, index).squeeze(1)
            selected_states.append(state * read_weights[:, slot : slot + 1])
        read_state = torch.cat(selected_states, dim=-1)
        logits = self.readout(torch.cat((read_state, query_embedding), dim=-1))
        if return_aux:
            return logits, {
                "balance_loss": balance_loss,
                "write_usage": usage.mean(dim=0).detach(),
            }
        return logits

def build_memory(cfg: Config, kv_dim: int, name: str) -> nn.Module:
    if name == "single128":
        return SingleBankMemory(cfg, kv_dim, 128)
    if name == "multi128x4":
        return MultiBankMemory(cfg, kv_dim, 128, 4)
    if name == "single512":
        return SingleBankMemory(cfg, kv_dim, 512)
    if name == "routed128x4":
        return RoutedMultiBankMemory(
            cfg, kv_dim, 128, 4, cfg.router_dim, cfg.route_topk
        )
    raise ValueError(name)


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


@torch.no_grad()
def extract_kv(
    cfg: Config,
    transformer: TinyKVTransformer,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> Dict[str, torch.Tensor]:
    batch = make_batch(cfg, batch_size, device, generator)
    _, kv = transformer(batch["tokens"], return_kv=True)
    batch["kv"] = kv
    return batch


@torch.no_grad()
def evaluate_memory(
    cfg: Config,
    transformer: TinyKVTransformer,
    memory: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    memory.eval()
    generator = torch.Generator(device=device).manual_seed(cfg.seed + 9999)
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    done = 0
    while done < cfg.eval_samples:
        b = min(cfg.eval_batch_size, cfg.eval_samples - done)
        batch = extract_kv(cfg, transformer, b, device, generator)
        logits = memory(batch["kv"], batch["query_keys"])
        total_loss += F.cross_entropy(logits, batch["targets"], reduction="sum").item()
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
    name: str,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, float], List[Dict[str, float]]]:
    torch.manual_seed(cfg.seed + 1000)
    kv_dim = cfg.n_layers * 2 * cfg.d_model
    memory = build_memory(cfg, kv_dim, name).to(device)
    optimizer = torch.optim.AdamW(
        memory.parameters(), lr=cfg.memory_lr, weight_decay=cfg.weight_decay
    )
    generator = torch.Generator(device=device).manual_seed(cfg.seed + 1001)
    history: List[Dict[str, float]] = []
    memory.train()
    for step in range(1, cfg.memory_steps + 1):
        batch = extract_kv(cfg, transformer, cfg.batch_size, device, generator)
        if isinstance(memory, RoutedMultiBankMemory):
            logits, aux = memory(batch["kv"], batch["query_keys"], return_aux=True)
            loss = F.cross_entropy(logits, batch["targets"]) + cfg.balance_weight * aux["balance_loss"]
        else:
            logits = memory(batch["kv"], batch["query_keys"])
            loss = F.cross_entropy(logits, batch["targets"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(memory.parameters(), cfg.grad_clip)
        optimizer.step()
        if step == 1 or step % cfg.log_every == 0:
            acc = (logits.argmax(dim=-1) == batch["targets"]).float().mean().item()
            history.append({"step": step, "train_loss": loss.item(), "train_accuracy": acc})
            print(f"[{name}] step={step:04d} loss={loss.item():.4f} acc={acc:.4f}", flush=True)
        if step % cfg.eval_every == 0 or step == cfg.memory_steps:
            metrics = evaluate_memory(cfg, transformer, memory, device)
            history.append(
                {
                    "step": step,
                    "eval_loss": metrics["loss"],
                    "eval_accuracy": metrics["accuracy"],
                }
            )
            print(f"[{name}] eval step={step:04d} {metrics}", flush=True)
    metrics = evaluate_memory(cfg, transformer, memory, device)
    return memory, metrics, history


def save_history_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--memory-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-pairs", type=int, default=None)
    parser.add_argument("--num-keys", type=int, default=None)
    parser.add_argument("--num-values", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-samples", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--dim-feedforward", type=int, default=None)
    parser.add_argument("--transformer-only", action="store_true")
    args = parser.parse_args()

    cfg = Config()
    for field in [
        "steps",
        "memory_steps",
        "seed",
        "output_dir",
        "device",
        "num_pairs",
        "num_keys",
        "num_values",
        "batch_size",
        "eval_samples",
        "eval_batch_size",
        "log_every",
        "eval_every",
        "d_model",
        "n_heads",
        "n_layers",
        "dim_feedforward",
    ]:
        value = getattr(args, field)
        if value is not None:
            setattr(cfg, field, value)
    if cfg.num_keys < cfg.num_pairs:
        raise ValueError("num_keys must be >= num_pairs")
    cfg.vocab_size = 1 + cfg.num_keys + cfg.num_values + 1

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
    if transformer_metrics["accuracy"] < 0.95:
        result = {
            "config": asdict(cfg),
            "transformer": transformer_metrics,
            "seconds": time.time() - started,
            "status": "teacher_not_ready",
        }
        with (output_dir / "transformer_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print("teacher_not_ready: accuracy below 0.95; memory training skipped", flush=True)
        print(f"all_done={output_dir.resolve()}", flush=True)
        return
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

    model_names = ["single128", "multi128x4", "routed128x4", "single512"]
    summaries: Dict[str, Dict[str, float]] = {}
    for name in model_names:
        memory, metrics, history = train_memory(cfg, transformer, name, device)
        params = sum(p.numel() for p in memory.parameters())
        if name == "single128":
            state_dim = 128
        elif name in {"multi128x4", "routed128x4"}:
            state_dim = 4 * 128
        else:
            state_dim = 512
        metrics = dict(metrics)
        metrics["params"] = float(params)
        metrics["state_dim"] = float(state_dim)
        metrics["state_bytes"] = float(state_dim * 4)
        summaries[name] = metrics
        save_history_csv(output_dir / f"{name}_history.csv", history)
        torch.save(memory.state_dict(), output_dir / f"{name}.pt")
        print(f"finished={name}: {metrics}", flush=True)

    seq_len = cfg.num_pairs * 2 + 2
    kv_dim = cfg.n_layers * 2 * cfg.d_model
    result = {
        "config": asdict(cfg),
        "transformer": transformer_metrics,
        "memory": summaries,
        "raw_kv_bytes": seq_len * kv_dim * 4,
        "seconds": time.time() - started,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"all_done={output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
