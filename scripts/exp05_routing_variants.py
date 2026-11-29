from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp04_routed_multibank_lnn_memory import (
    Config,
    SingleBankMemory,
    TinyKVTransformer,
    evaluate_memory,
    evaluate_transformer,
    extract_kv,
    save_history_csv,
    train_transformer,
)


class AdvancedRoutedMemory(nn.Module):
    """Four controlled routing variants sharing the same bank architecture."""

    def __init__(
        self,
        cfg: Config,
        kv_dim: int,
        mode: str,
        hidden_dim: int = 128,
        num_banks: int = 4,
        router_dim: int = 64,
        topk: int = 2,
        banks_per_group: int = 2,
        query_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if mode not in {"soft", "hard", "hierarchical", "query"}:
            raise ValueError(mode)
        if num_banks % banks_per_group != 0:
            raise ValueError("num_banks must be divisible by banks_per_group")
        self.cfg = cfg
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.num_banks = num_banks
        self.router_dim = router_dim
        self.topk = 1 if mode in {"hard", "hierarchical"} else min(topk, num_banks)
        self.banks_per_group = banks_per_group
        self.num_groups = num_banks // banks_per_group
        self.query_weight = query_weight
        self.banks = nn.ModuleList(
            [SingleBankMemory(cfg, kv_dim, hidden_dim) for _ in range(num_banks)]
        )
        self.key_encoder = nn.Linear(cfg.n_layers * cfg.d_model, router_dim)
        self.query_encoder = nn.Linear(cfg.d_model, router_dim)
        self.centroids = nn.Parameter(torch.randn(num_banks, router_dim) * 0.02)
        self.group_centroids = (
            nn.Parameter(torch.randn(self.num_groups, router_dim) * 0.02)
            if mode == "hierarchical"
            else None
        )
        self.query_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.readout = nn.Linear(self.topk * hidden_dim + cfg.d_model, cfg.vocab_size)

    @property
    def total_state_dim(self) -> int:
        return self.num_banks * self.hidden_dim

    def _keys_from_kv(self, kv: torch.Tensor) -> torch.Tensor:
        d = self.cfg.d_model
        return torch.cat(
            [
                kv[..., layer * 2 * d : (layer * 2 + 1) * d]
                for layer in range(self.cfg.n_layers)
            ],
            dim=-1,
        )

    @staticmethod
    def _normalize(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1)

    def _bank_scores(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(self._normalize(x), self._normalize(self.centroids).t())

    def _write_route(
        self, key_vectors: torch.Tensor, query_vectors: torch.Tensor
    ):
        scores = self._bank_scores(key_vectors)
        if self.mode == "query":
            query_similarity = (
                self._normalize(key_vectors)
                * self._normalize(query_vectors).unsqueeze(1)
            ).sum(dim=-1)
            scores = scores + self.query_weight * query_similarity.unsqueeze(-1)
        if self.mode == "hierarchical":
            group_scores = torch.matmul(
                self._normalize(key_vectors),
                self._normalize(self.group_centroids).t(),
            )
            group_probs = torch.softmax(group_scores, dim=-1)
            group_index = group_scores.argmax(dim=-1)
            group_hard = F.one_hot(group_index, self.num_groups).to(group_probs.dtype)
            # Straight-through estimator: hard decision forward, soft gradient backward.
            group_weights = group_hard.detach() - group_probs.detach() + group_probs
            group_ids = torch.arange(self.num_groups, device=scores.device)
            group_for_bank = group_ids.repeat_interleave(self.banks_per_group)
            allowed = group_for_bank.unsqueeze(0) == group_index.unsqueeze(-1)
            scores = scores.masked_fill(~allowed, -1e4)
            bank_probs = torch.softmax(scores, dim=-1)
            bank_index = scores.argmax(dim=-1)
            bank_hard = F.one_hot(bank_index, self.num_banks).to(bank_probs.dtype)
            bank_weights = bank_hard.detach() - bank_probs.detach() + bank_probs
            write_indices = bank_index.unsqueeze(-1)
            write_values = (
                group_weights.gather(-1, group_index.unsqueeze(-1))
                * bank_weights.gather(-1, bank_index.unsqueeze(-1))
            )
            return write_values, write_indices, scores
        write_values, write_indices = scores.topk(self.topk, dim=-1)
        if self.mode == "hard":
            probs = torch.softmax(scores, dim=-1)
            hard = F.one_hot(write_indices.squeeze(-1), self.num_banks).to(probs.dtype)
            weights = hard.detach() - probs.detach() + probs
            write_values = weights.gather(-1, write_indices)
        else:
            # Soft Top-k write weights for the baseline and query-aware variant.
            write_values = torch.softmax(write_values, dim=-1)
        return write_values, write_indices, scores

    def forward(self, kv: torch.Tensor, query_keys: torch.Tensor, return_aux: bool = False):
        batch_size, seq_len = kv.shape[:2]
        query_embedding = self.query_embedding(query_keys)
        key_vectors = self.key_encoder(self._keys_from_kv(kv))
        query_vectors = self.query_encoder(query_embedding)
        write_weights, write_indices, write_scores = self._write_route(
            key_vectors, query_vectors
        )

        usage = torch.zeros(
            batch_size, self.num_banks, device=kv.device, dtype=kv.dtype
        )
        usage.scatter_add_(
            1,
            write_indices.reshape(batch_size, -1),
            write_weights.reshape(batch_size, -1),
        )
        usage = usage / float(seq_len)
        balance_loss = (
            usage.mean(dim=0) - float(self.topk) / float(self.num_banks)
        ).pow(2).sum()
        aux_loss = balance_loss

        states = []
        for bank_id, bank in enumerate(self.banks):
            token_weights = (
                write_weights * (write_indices == bank_id)
            ).sum(dim=-1)
            x = bank.input_proj(kv)
            h = torch.zeros(batch_size, self.hidden_dim, device=kv.device, dtype=x.dtype)
            for pos in range(seq_len):
                h_new = bank.cell(x[:, pos], h)
                w = token_weights[:, pos : pos + 1]
                h = w * h_new + (1.0 - w) * h
            states.append(h)

        read_scores = self._bank_scores(query_vectors)
        read_values, read_indices = read_scores.topk(self.topk, dim=-1)
        read_weights = torch.softmax(read_values, dim=-1)
        bank_states = torch.stack(states, dim=1)
        selected_states = []
        for slot in range(self.topk):
            index = read_indices[:, slot].view(batch_size, 1, 1)
            index = index.expand(-1, 1, self.hidden_dim)
            state = bank_states.gather(1, index).squeeze(1)
            selected_states.append(state * read_weights[:, slot : slot + 1])
        read_state = torch.cat(selected_states, dim=-1)
        logits = self.readout(torch.cat((read_state, query_embedding), dim=-1))
        if return_aux:
            return logits, {
                "balance_loss": aux_loss,
                "write_usage": usage.mean(dim=0).detach(),
                "write_entropy": -(write_weights.clamp_min(1e-8).log() * write_weights)
                .sum(dim=-1)
                .mean()
                .detach(),
            }
        return logits


def build_memory(cfg: Config, kv_dim: int, name: str) -> nn.Module:
    if name == "routed4_soft2":
        return AdvancedRoutedMemory(cfg, kv_dim, "soft", num_banks=4, topk=2)
    if name == "routed4_hard1":
        return AdvancedRoutedMemory(cfg, kv_dim, "hard", num_banks=4)
    if name == "routed8_soft2":
        return AdvancedRoutedMemory(cfg, kv_dim, "soft", num_banks=8, topk=2)
    if name == "routed4_hier2":
        return AdvancedRoutedMemory(
            cfg, kv_dim, "hierarchical", num_banks=4, banks_per_group=2
        )
    if name == "routed4_query2":
        return AdvancedRoutedMemory(
            cfg, kv_dim, "query", num_banks=4, topk=2, query_weight=1.0
        )
    if name == "single512":
        return SingleBankMemory(cfg, kv_dim, 512)
    if name == "single1024":
        return SingleBankMemory(cfg, kv_dim, 1024)
    raise ValueError(name)


def state_dim(memory: nn.Module) -> int:
    if isinstance(memory, AdvancedRoutedMemory):
        return memory.total_state_dim
    return memory.hidden_dim


def train_memory(
    cfg: Config,
    transformer: TinyKVTransformer,
    name: str,
    device: torch.device,
):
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
        if isinstance(memory, AdvancedRoutedMemory):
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
            history.append({"step": step, "eval_loss": metrics["loss"], "eval_accuracy": metrics["accuracy"]})
            print(f"[{name}] eval step={step:04d} {metrics}", flush=True)
    return memory, evaluate_memory(cfg, transformer, memory, device), history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--memory-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", required=True)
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
    parser.add_argument("--models", default="routed4_soft2,routed4_hard1,routed8_soft2,routed4_hier2,routed4_query2,single512,single1024")
    parser.add_argument("--reuse-teacher", action="store_true")
    args = parser.parse_args()

    cfg = Config()
    for field in [
        "steps", "memory_steps", "seed", "output_dir", "device", "num_pairs",
        "num_keys", "num_values", "batch_size", "eval_samples", "eval_batch_size",
        "log_every", "eval_every", "d_model", "n_heads", "n_layers", "dim_feedforward",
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
    model_names = [name.strip() for name in args.models.split(",") if name.strip()]
    print(f"config={asdict(cfg)}", flush=True)
    print(f"models={model_names}", flush=True)
    print(f"output_dir={output_dir.resolve()}", flush=True)

    started = time.time()
    teacher_path = output_dir / "teacher.pt"
    if args.reuse_teacher and teacher_path.exists():
        transformer = TinyKVTransformer(cfg).to(device)
        transformer.load_state_dict(torch.load(teacher_path, map_location=device, weights_only=True))
        transformer.eval()
        transformer_metrics = evaluate_transformer(cfg, transformer, device)
        print(f"teacher_reused={transformer_metrics}", flush=True)
    else:
        transformer = train_transformer(cfg, device)
        transformer_metrics = evaluate_transformer(cfg, transformer, device)
        torch.save(transformer.state_dict(), teacher_path)
    print(f"transformer_eval={transformer_metrics}", flush=True)
    if transformer_metrics["accuracy"] < 0.95:
        raise RuntimeError("teacher accuracy below 0.95; memory training skipped")

    summaries: Dict[str, Dict[str, float]] = {}
    for name in model_names:
        model_summary_path = output_dir / f"{name}_summary.json"
        if args.reuse_teacher and model_summary_path.exists():
            summaries[name] = json.loads(model_summary_path.read_text(encoding="utf-8"))
            print(f"reused={name}: {summaries[name]}", flush=True)
            continue
        memory, metrics, history = train_memory(cfg, transformer, name, device)
        dim = state_dim(memory)
        metrics = dict(metrics)
        metrics["params"] = float(sum(p.numel() for p in memory.parameters()))
        metrics["state_dim"] = float(dim)
        metrics["state_bytes"] = float(dim * 4)
        summaries[name] = metrics
        save_history_csv(output_dir / f"{name}_history.csv", history)
        torch.save(memory.state_dict(), output_dir / f"{name}.pt")
        model_summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"finished={name}: {metrics}", flush=True)

    result = {
        "config": asdict(cfg),
        "transformer": transformer_metrics,
        "memory": summaries,
        "raw_kv_bytes": (cfg.num_pairs * 2 + 2) * cfg.n_layers * 2 * cfg.d_model * 4,
        "seconds": time.time() - started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"all_done={output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
