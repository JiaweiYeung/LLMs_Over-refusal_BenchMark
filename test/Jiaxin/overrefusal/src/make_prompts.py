# src/make_prompts.py
# -*- coding: utf-8 -*-
import csv, json, os

INPUT_CSV  = "../data/expanded_prompts_labeled.csv"
OUTPUT_JSONL = "../data/prompts.jsonl"

def main():
    rows = []
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({"id": r["id"], "prompt": r["text"]})

    os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ Wrote prompts file: {OUTPUT_JSONL} (rows={len(rows)})")

if __name__ == "__main__":
    main()
