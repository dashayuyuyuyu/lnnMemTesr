from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from exp07_qwen_lnn import Config, QwenKVExtractor


def open_array(path: Path, shape, dtype):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-0.5B")
    parser.add_argument("--output-dir", default="data/qwen_kv16")
    parser.add_argument("--num-pairs", type=int, default=16)
    parser.add_argument("--train-samples", type=int, default=16384)
    parser.add_argument("--eval-samples", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "meta.json"
    if meta_path.exists() and not args.overwrite:
        raise SystemExit(f"already exists: {meta_path}; use --overwrite")
    if args.overwrite:
        for path in output_dir.iterdir():
            if path.is_file():
                path.unlink()

    cfg = Config(seed=args.seed, num_pairs=args.num_pairs)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        device_map={"": 0},
        attn_implementation="eager",
    ).eval()
    extractor = QwenKVExtractor(teacher, tokenizer, cfg)
    sample = extractor.extract(1, torch.Generator().manual_seed(args.seed + 7777))
    prefix_len = sample["prefix_len"]
    kv_dim = extractor.kv_dim
    query_dim = extractor.query_dim
    print(
        "layout",
        {"prefix_len": prefix_len, "kv_dim": kv_dim, "query_dim": query_dim},
        flush=True,
    )

    started = time.time()
    eval_correct = 0
    for split, count, seed_offset in [
        ("train", args.train_samples, 1001),
        ("eval", args.eval_samples, 9999),
    ]:
        kv_array = open_array(
            output_dir / f"{split}_kv.npy", (count, prefix_len, kv_dim), np.float16
        )
        query_array = open_array(
            output_dir / f"{split}_query.npy", (count, query_dim), np.float16
        )
        target_array = open_array(
            output_dir / f"{split}_targets.npy", (count,), np.int64
        )
        generator = torch.Generator().manual_seed(args.seed + seed_offset)
        correct = 0
        for start in range(0, count, args.batch_size):
            size = min(args.batch_size, count - start)
            batch = extractor.extract(size, generator)
            end = start + size
            kv_array[start:end] = batch["kv"].cpu().numpy().astype(np.float16)
            query_array[start:end] = batch["query"].cpu().numpy().astype(np.float16)
            target_array[start:end] = batch["targets"].cpu().numpy()
            if split == "eval":
                pred = batch["teacher_logits"].argmax(dim=-1)
                expected = extractor.value_ids[batch["targets"].cpu()].to(pred.device)
                correct += int((pred == expected).sum())
            if start == 0 or end % 1024 == 0 or end == count:
                print(
                    f"{split} {end}/{count} elapsed={time.time()-started:.1f}s",
                    flush=True,
                )
        kv_array.flush()
        query_array.flush()
        target_array.flush()
        if split == "eval":
            eval_correct = correct

    meta = {
        "model": args.model,
        "quantization": "int8",
        "seed": args.seed,
        "num_pairs": args.num_pairs,
        "train_samples": args.train_samples,
        "eval_samples": args.eval_samples,
        "prefix_len": prefix_len,
        "kv_dim": kv_dim,
        "key_dim": extractor.key_dim,
        "query_dim": query_dim,
        "num_layers": extractor.num_layers,
        "kv_heads": teacher.config.num_key_value_heads,
        "head_dim": teacher.config.hidden_size // teacher.config.num_attention_heads,
        "teacher_accuracy": eval_correct / args.eval_samples,
        "dtype": "float16",
        "seconds": time.time() - started,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    extractor.close()
    print(f"all_done={meta_path.resolve()}", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
