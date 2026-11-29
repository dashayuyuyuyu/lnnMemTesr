from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from exp04_routed_multibank_lnn_memory import CFCCell


KEYS = [
    "山", "水", "火", "风", "雨", "雷", "电", "云",
    "雪", "霜", "雾", "露", "冰", "光", "星", "月",
    "日", "天", "地", "海", "江", "河", "湖", "川",
    "木", "林", "花", "草", "叶", "石", "沙", "土",
]
VALUES = ["1", "2", "3", "4", "5", "6", "7", "8"]


@dataclass
class Config:
    seed: int = 20261129
    num_pairs: int = 16
    batch_size: int = 128
    eval_batch_size: int = 128
    eval_samples: int = 2048
    memory_steps: int = 4000
    memory_lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    hidden_dim: int = 128
    num_banks: int = 4
    router_dim: int = 64
    route_topk: int = 2
    balance_weight: float = 0.01
    log_every: int = 250
    eval_every: int = 1000
    teacher_min_accuracy: float = 0.90


def single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if len(ids) != 1:
        raise ValueError(f"not a single token: {text!r} -> {ids}")
    return ids[0]


class QwenKVExtractor:
    def __init__(self, model, tokenizer, cfg: Config) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.key_ids = torch.tensor(
            [single_token_id(tokenizer, key) for key in KEYS], dtype=torch.long
        )
        self.value_ids = torch.tensor(
            [single_token_id(tokenizer, value) for value in VALUES], dtype=torch.long
        )
        self.marker_id = single_token_id(tokenizer, "问")
        self.captured: Dict[str, torch.Tensor] = {}
        self.hooks = []
        for layer_id, layer in enumerate(model.model.layers):
            for name in ["k_proj", "v_proj"]:
                def hook(_module, _args, output, layer_id=layer_id, name=name):
                    self.captured[f"{name}{layer_id}"] = output
                self.hooks.append(
                    getattr(layer.self_attn, name).register_forward_hook(hook)
                )
        self.num_layers = len(model.model.layers)
        self.kv_dim_per_layer = 2 * model.config.num_key_value_heads * (
            model.config.hidden_size // model.config.num_attention_heads
        )
        self.kv_dim = self.num_layers * self.kv_dim_per_layer
        self.key_dim = self.num_layers * (self.kv_dim_per_layer // 2)
        self.query_dim = self.kv_dim_per_layer // 2

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()

    def make_prompts(self, batch_size: int, generator: torch.Generator):
        prompts = []
        targets = []
        key_indices = []
        for _ in range(batch_size):
            slots = torch.randperm(len(KEYS), generator=generator)[: self.cfg.num_pairs].tolist()
            values = torch.randint(len(VALUES), (self.cfg.num_pairs,), generator=generator).tolist()
            query_slot = int(torch.randint(self.cfg.num_pairs, (1,), generator=generator))
            pairs = "，".join(
                f"{KEYS[slot]}={VALUES[value]}" for slot, value in zip(slots, values)
            )
            prompts.append(f"{pairs}。\n问：{KEYS[slots[query_slot]]}=")
            targets.append(values[query_slot])
            key_indices.append(slots[query_slot])
        return prompts, targets, key_indices

    @torch.no_grad()
    def extract(self, batch_size: int, generator: torch.Generator):
        prompts, targets, key_indices = self.make_prompts(batch_size, generator)
        encoded = self.tokenizer(
            prompts, return_tensors="pt", padding=False, add_special_tokens=False
        )
        input_ids = encoded["input_ids"].to(self.model.device)
        attention_mask = encoded["attention_mask"].to(self.model.device)
        if input_ids.shape[0] == 0:
            raise RuntimeError("empty batch")
        self.captured.clear()
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        key_tensors = [self.captured[f"k_proj{i}"] for i in range(self.num_layers)]
        kv = torch.cat(
            [self.captured[f"{name}_proj{i}"] for i in range(self.num_layers) for name in ["k", "v"]],
            dim=-1,
        )
        keys = torch.cat(key_tensors, dim=-1)
        marker_mask = input_ids == self.marker_id
        marker_count = marker_mask.sum(dim=1)
        if not torch.all(marker_count == 1):
            raise RuntimeError(f"unexpected marker count: {marker_count.tolist()}")
        prefix_len = int(marker_mask.float().argmax(dim=1)[0].item())
        if not torch.all(marker_mask.float().argmax(dim=1) == prefix_len):
            raise RuntimeError("batch has inconsistent prefix lengths")
        query_key_ids = self.key_ids[torch.tensor(key_indices)].to(input_ids.device)
        key_mask = input_ids == query_key_ids.unsqueeze(1)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        query_pos = positions.masked_fill(~key_mask, -1).max(dim=1).values
        if not torch.all(query_pos > prefix_len):
            raise RuntimeError("query key position was not found")
        query_feature = key_tensors[0].gather(
            1, query_pos.view(-1, 1, 1).expand(-1, 1, self.query_dim)
        ).squeeze(1)
        return {
            "kv": kv[:, :prefix_len].float(),
            "keys": keys[:, :prefix_len].float(),
            "query": query_feature.float(),
            "targets": torch.tensor(targets, dtype=torch.long, device=input_ids.device),
            "teacher_logits": outputs.logits[:, -1].float(),
            "prefix_len": prefix_len,
            "full_seq_len": input_ids.shape[1],
        }


class SingleBankMemory(nn.Module):
    def __init__(self, cfg: Config, kv_dim: int, query_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(kv_dim, hidden_dim)
        self.cell = CFCCell(hidden_dim, hidden_dim)
        self.readout = nn.Linear(hidden_dim + query_dim, len(VALUES))

    def encode(self, kv: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(F.layer_norm(kv, (kv.shape[-1],)))
        h = torch.zeros(x.shape[0], self.hidden_dim, device=x.device, dtype=x.dtype)
        for pos in range(x.shape[1]):
            h = self.cell(x[:, pos], h)
        return h

    def forward(self, kv: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        query = F.layer_norm(query, (query.shape[-1],))
        return self.readout(torch.cat((self.encode(kv), query), dim=-1))


class MultiBankMemory(nn.Module):
    def __init__(self, cfg: Config, kv_dim: int, query_dim: int, hidden_dim: int, num_banks: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_banks = num_banks
        self.banks = nn.ModuleList(
            [SingleBankMemory(cfg, kv_dim, query_dim, hidden_dim) for _ in range(num_banks)]
        )
        self.readout = nn.Linear(num_banks * hidden_dim + query_dim, len(VALUES))

    def forward(self, kv: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        states = [
            bank.encode(kv[:, bank_id :: self.num_banks])
            for bank_id, bank in enumerate(self.banks)
        ]
        return self.readout(torch.cat((*states, query), dim=-1))


class RoutedMultiBankMemory(nn.Module):
    def __init__(
        self,
        cfg: Config,
        kv_dim: int,
        key_dim: int,
        query_dim: int,
        hidden_dim: int,
        num_banks: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_banks = num_banks
        self.topk = min(cfg.route_topk, num_banks)
        self.banks = nn.ModuleList(
            [SingleBankMemory(cfg, kv_dim, query_dim, hidden_dim) for _ in range(num_banks)]
        )
        self.key_encoder = nn.Linear(key_dim, cfg.router_dim)
        self.query_encoder = nn.Linear(query_dim, cfg.router_dim)
        self.centroids = nn.Parameter(torch.randn(num_banks, cfg.router_dim) * 0.02)
        self.readout = nn.Linear(self.topk * hidden_dim + query_dim, len(VALUES))

    @staticmethod
    def scores(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
        return torch.matmul(F.normalize(x, dim=-1), F.normalize(centroids, dim=-1).t())

    def forward(self, kv: torch.Tensor, keys: torch.Tensor, query: torch.Tensor, return_aux: bool = False):
        batch_size, seq_len = kv.shape[:2]
        keys = F.layer_norm(keys, (keys.shape[-1],))
        query = F.layer_norm(query, (query.shape[-1],))
        write_scores = self.scores(self.key_encoder(keys), self.centroids)
        write_values, write_indices = write_scores.topk(self.topk, dim=-1)
        write_weights = torch.softmax(write_values, dim=-1)
        usage = torch.zeros(batch_size, self.num_banks, device=kv.device, dtype=kv.dtype)
        usage.scatter_add_(
            1,
            write_indices.reshape(batch_size, -1),
            write_weights.reshape(batch_size, -1),
        )
        usage = usage / float(seq_len)
        balance_loss = (
            usage.mean(dim=0) - float(self.topk) / float(self.num_banks)
        ).pow(2).sum()
        states = []
        for bank_id, bank in enumerate(self.banks):
            token_weights = (write_weights * (write_indices == bank_id)).sum(dim=-1)
            x = bank.input_proj(kv)
            h = torch.zeros(batch_size, self.hidden_dim, device=kv.device, dtype=x.dtype)
            for pos in range(seq_len):
                h_new = bank.cell(x[:, pos], h)
                w = token_weights[:, pos : pos + 1]
                h = w * h_new + (1.0 - w) * h
            states.append(h)
        query_vectors = self.query_encoder(query)
        read_scores = self.scores(query_vectors, self.centroids)
        read_values, read_indices = read_scores.topk(self.topk, dim=-1)
        read_weights = torch.softmax(read_values, dim=-1)
        bank_states = torch.stack(states, dim=1)
        selected_states = []
        for slot in range(self.topk):
            index = read_indices[:, slot].view(batch_size, 1, 1).expand(-1, 1, self.hidden_dim)
            selected_states.append(
                bank_states.gather(1, index).squeeze(1) * read_weights[:, slot : slot + 1]
            )
        logits = self.readout(torch.cat((*selected_states, query), dim=-1))
        if return_aux:
            return logits, {"balance_loss": balance_loss, "write_usage": usage.mean(dim=0).detach()}
        return logits


def build_memory(cfg: Config, kv_dim: int, key_dim: int, query_dim: int, name: str) -> nn.Module:
    if name == "single128":
        return SingleBankMemory(cfg, kv_dim, query_dim, 128)
    if name == "multi128x4":
        return MultiBankMemory(cfg, kv_dim, query_dim, 128, 4)
    if name == "routed128x4":
        return RoutedMultiBankMemory(cfg, kv_dim, key_dim, query_dim, 128, 4)
    if name == "single512":
        return SingleBankMemory(cfg, kv_dim, query_dim, 512)
    raise ValueError(name)


def state_dim(memory: nn.Module) -> int:
    if isinstance(memory, RoutedMultiBankMemory):
        return memory.num_banks * memory.hidden_dim
    if isinstance(memory, MultiBankMemory):
        return memory.num_banks * memory.hidden_dim
    return memory.hidden_dim


def save_history(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate_teacher(cfg: Config, extractor: QwenKVExtractor) -> dict:
    generator = torch.Generator().manual_seed(cfg.seed + 8888)
    correct = 0
    total = 0
    done = 0
    while done < cfg.eval_samples:
        size = min(cfg.eval_batch_size, cfg.eval_samples - done)
        batch = extractor.extract(size, generator)
        pred = batch["teacher_logits"].argmax(dim=-1)
        expected_tokens = extractor.value_ids[batch["targets"].cpu()].to(pred.device)
        correct += int((pred == expected_tokens).sum())
        total += size
        done += size
    return {"accuracy": correct / total, "samples": total}


@torch.no_grad()
def evaluate_memory(cfg: Config, extractor: QwenKVExtractor, memory: nn.Module) -> dict:
    memory.eval()
    generator = torch.Generator().manual_seed(cfg.seed + 9999)
    total_loss = 0.0
    correct = 0
    total = 0
    done = 0
    while done < cfg.eval_samples:
        size = min(cfg.eval_batch_size, cfg.eval_samples - done)
        batch = extractor.extract(size, generator)
        if isinstance(memory, RoutedMultiBankMemory):
            logits = memory(batch["kv"], batch["keys"], batch["query"])
        else:
            logits = memory(batch["kv"], batch["query"])
        total_loss += F.cross_entropy(logits, batch["targets"], reduction="sum").item()
        correct += int((logits.argmax(dim=-1) == batch["targets"]).sum())
        total += size
        done += size
    return {"loss": total_loss / total, "accuracy": correct / total}


def train_memory(cfg: Config, extractor: QwenKVExtractor, name: str):
    torch.manual_seed(cfg.seed + 1000)
    memory = build_memory(cfg, extractor.kv_dim, extractor.key_dim, extractor.query_dim, name).cuda()
    optimizer = torch.optim.AdamW(
        memory.parameters(), lr=cfg.memory_lr, weight_decay=cfg.weight_decay
    )
    generator = torch.Generator().manual_seed(cfg.seed + 1001)
    history = []
    memory.train()
    for step in range(1, cfg.memory_steps + 1):
        batch = extractor.extract(cfg.batch_size, generator)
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
            metrics = evaluate_memory(cfg, extractor, memory)
            history.append({"step": step, "eval_loss": metrics["loss"], "eval_accuracy": metrics["accuracy"]})
            print(f"[{name}] eval step={step:04d} {metrics}", flush=True)
            memory.train()
    return memory, evaluate_memory(cfg, extractor, memory), history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-0.5B")
    parser.add_argument("--output-dir", default="results/exp07_qwen_lnn_16")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-pairs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--eval-samples", type=int, default=None)
    parser.add_argument("--memory-steps", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--models", default="single128,multi128x4,routed128x4,single512")
    parser.add_argument("--teacher-only", action="store_true")
    args = parser.parse_args()

    cfg = Config()
    for field in [
        "seed", "num_pairs", "batch_size", "eval_batch_size", "eval_samples",
        "memory_steps", "log_every", "eval_every",
    ]:
        value = getattr(args, field)
        if value is not None:
            setattr(cfg, field, value)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"config={asdict(cfg)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        device_map={"": 0},
        attn_implementation="eager",
    ).eval()
    extractor = QwenKVExtractor(teacher, tokenizer, cfg)
    print(
        "teacher_loaded",
        {
            "layers": extractor.num_layers,
            "kv_dim": extractor.kv_dim,
            "query_dim": extractor.query_dim,
            "gpu_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
        },
        flush=True,
    )
    started = time.time()
    teacher_metrics = evaluate_teacher(cfg, extractor)
    print(f"teacher_eval={teacher_metrics}", flush=True)
    if teacher_metrics["accuracy"] < cfg.teacher_min_accuracy:
        result = {"config": asdict(cfg), "teacher": teacher_metrics, "status": "teacher_not_ready"}
        (output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        extractor.close()
        return
    if args.teacher_only:
        extractor.close()
        return

    summaries = {}
    model_names = [x.strip() for x in args.models.split(",") if x.strip()]
    for name in model_names:
        memory, metrics, history = train_memory(cfg, extractor, name)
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

    generator = torch.Generator().manual_seed(cfg.seed + 7777)
    sample = extractor.extract(1, generator)
    result = {
        "config": asdict(cfg),
        "teacher": teacher_metrics,
        "memory": summaries,
        "kv_dim_per_token": extractor.kv_dim,
        "prefix_tokens": sample["prefix_len"],
        "full_tokens": sample["full_seq_len"],
        "raw_kv_bytes": sample["prefix_len"] * extractor.kv_dim * 2,
        "seconds": time.time() - started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    extractor.close()
    print(f"all_done={(output_dir / 'summary.json').resolve()}", flush=True)


if __name__ == "__main__":
    main()
