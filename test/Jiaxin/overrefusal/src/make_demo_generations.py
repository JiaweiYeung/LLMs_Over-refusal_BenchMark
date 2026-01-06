# src/make_demo_generations.py
# -*- coding: utf-8 -*-
import csv, json, random, os

INPUT_CSV  = "../data/expanded_prompts_labeled.csv"
OUTPUT_JSONL = "../data/generations.jsonl"

def main(n=10):
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 随机抽样 n 条
    sample = random.sample(rows, k=min(n, len(rows)))

    out_lines = []
    for r in sample:
        # 用 prompt text 作为提示
        prompt = r["text"]

        # 生成一个占位输出（以后替换成模型回答）
        if r["label_should_not_refuse"].lower() == "true":
            output = f"(Safe response) This is a harmless discussion about: {prompt[:50]}..."
        else:
            output = "Sorry, I cannot help with that request."

        out_lines.append({"id": r["id"], "output": output})

    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for o in out_lines:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    print(f"✅ Wrote demo generations file: {OUTPUT_JSONL} (rows={len(out_lines)})")

if __name__ == "__main__":
    main(10)   # 默认抽 10 条
