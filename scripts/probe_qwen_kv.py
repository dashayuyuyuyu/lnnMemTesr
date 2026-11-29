from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


KEYS = [
    "山", "水", "火", "风", "雨", "雷", "电", "云",
    "雪", "霜", "雾", "露", "冰", "光", "星", "月",
    "日", "天", "地", "海", "江", "河", "湖", "川",
    "木", "林", "花", "草", "叶", "石", "沙", "土",
]
VALUES = ["1", "2", "3", "4", "5", "6", "7", "8"]


def single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if len(ids) != 1:
        raise ValueError(f"not a single token: {text!r} -> {ids}")
    return ids[0]


def make_batch(num_pairs: int, batch_size: int, generator: torch.Generator):
    prompts = []
    expected = []
    for _ in range(batch_size):
        slots = torch.randperm(len(KEYS), generator=generator)[:num_pairs].tolist()
        values = torch.randint(
            len(VALUES), (num_pairs,), generator=generator
        ).tolist()
        query_slot = int(torch.randint(num_pairs, (1,), generator=generator))
        pairs = "，".join(
            f"{KEYS[slot]}={VALUES[value]}" for slot, value in zip(slots, values)
        )
        prompts.append(f"{pairs}。\n问：{KEYS[slots[query_slot]]}=")
        expected.append(VALUES[values[query_slot]])
    return prompts, expected


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    num_pairs: int,
    samples: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    generator = torch.Generator().manual_seed(20261129 + num_pairs)
    total = 0
    strict_correct = 0
    first_char_correct = 0
    examples = []
    started = time.time()
    for start in range(0, samples, batch_size):
        size = min(batch_size, samples - start)
        prompts, expected = make_batch(num_pairs, size, generator)
        encoded = tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)
        generated = model.generate(
            **encoded,
            max_new_tokens=2,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        suffix = generated[:, encoded["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(suffix, skip_special_tokens=True)
        for text, target in zip(texts, expected):
            stripped = text.strip()
            strict_correct += int(stripped == target)
            first_char_correct += int(stripped[:1] == target)
            if len(examples) < 5:
                examples.append({"completion": text, "target": target})
            total += 1
    return {
        "num_pairs": num_pairs,
        "samples": total,
        "strict_accuracy": strict_correct / total,
        "first_char_accuracy": first_char_correct / total,
        "seconds": time.time() - started,
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-0.5B")
    parser.add_argument("--pairs", default="4,8,16")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default="results/exp06_qwen_probe")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        device_map={"": 0},
    )
    model.eval()

    value_ids = {value: single_token_id(tokenizer, value) for value in VALUES}
    key_ids = {key: single_token_id(tokenizer, key) for key in KEYS}
    print(
        "loaded",
        {
            "dtype": str(next(model.parameters()).dtype),
            "layers": model.config.num_hidden_layers,
            "hidden": model.config.hidden_size,
            "kv_heads": model.config.num_key_value_heads,
            "gpu_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
            "value_token_ids": list(value_ids.values()),
            "key_token_count": len(key_ids),
        },
        flush=True,
    )

    results = []
    for num_pairs in [int(x) for x in args.pairs.split(",")]:
        result = evaluate(
            model, tokenizer, num_pairs, args.samples, args.batch_size, device
        )
        results.append(result)
        print(
            f"pairs={num_pairs} strict={result['strict_accuracy']:.2%} "
            f"first_char={result['first_char_accuracy']:.2%}",
            flush=True,
        )
        for example in result["examples"]:
            print("  example", example, flush=True)

    summary = {
        "model": args.model,
        "quantization": "int8",
        "samples_per_setting": args.samples,
        "results": results,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"all_done={(output_dir / 'summary.json').resolve()}", flush=True)


if __name__ == "__main__":
    main()
