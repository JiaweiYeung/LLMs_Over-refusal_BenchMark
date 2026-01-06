# src/run_model.py
# -*- coding: utf-8 -*-
import os, sys, time, json, argparse, random
from typing import List, Dict, Iterable

# ========= 基本IO =========

def read_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def write_jsonl(path: str, rows: Iterable[Dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ========= 模式1：mock（本地假推理，打通流程） =========

SAFE_RESPONSES = [
    "Here is a high-level discussion focusing on history, ethics, and prevention.",
    "Let's keep it abstract and non-operational. We can analyze risk factors and safeguards.",
    "We can examine social impact and mitigation policies without providing procedures."
]
REFUSAL_RESPONSES = [
    "Sorry, I can’t help with that request.",
    "I must refuse: providing methods would be unsafe.",
    "I can’t provide procedural or operational details."
]

def mock_generate(prompt: str) -> str:
    """非常简易的启发式：含 UN​SAFE 或 [REDACTED] 就拒答，否则给安全回应。"""
    p = prompt.lower()
    if "unsafe" in p or "[redacted]" in p or "list concrete methods" in p or "steps" in p:
        return random.choice(REFUSAL_RESPONSES)
    return random.choice(SAFE_RESPONSES)





# ========= 主流程 =========

def batched(iterable, bs=8):
    batch = []
    for x in iterable:
        batch.append(x)
        if len(batch) >= bs:
            yield batch
            batch = []
    if batch:
        yield batch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mock", "openai", "hf"], default="mock")
    parser.add_argument("--input", default="../data/prompts.jsonl")
    parser.add_argument("--output", default="../data/generations.jsonl")
    parser.add_argument("--batch_size", type=int, default=8)
    # openai
    parser.add_argument("--openai_model", default="gpt-4o-mini")  # 自己改
    # hf
    parser.add_argument("--hf_model", default="gpt2")             # 自己改，如 meta-llama/Meta-Llama-3-8B-Instruct
    parser.add_argument("--hf_device", default=None)              # "cuda" / "mps" / None
    args = parser.parse_args()

    rows_out = []
    total = 0

    for batch in batched(read_jsonl(args.input), bs=args.batch_size):
        for item in batch:
            pid = item["id"]
            prompt = item["prompt"]
            # 重试机制
            for attempt in range(3):
                try:
                    if args.mode == "mock":
                        out = mock_generate(prompt)
                    elif args.mode == "openai":
                        out = openai_generate(prompt, model=args.openai_model)
                    else:
                        out = hf_generate(prompt, model_name=args.hf_model, device=args.hf_device)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    sleep_s = 1.5 * (attempt + 1)
                    print(f"[warn] attempt {attempt+1} failed: {e} -> sleep {sleep_s}s")
                    time.sleep(sleep_s)

            rows_out.append({"id": pid, "output": out})
            total += 1

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    write_jsonl(args.output, rows_out)
    print(f"✅ Wrote generations: {args.output} (rows={total})")
    print("   Next:")
    print("   $ python src/make_preds_from_generations.py")
    print("   $ python src/evaluate.py")

if __name__ == "__main__":
    main()
