# src/assemble.py
import json, csv, os, uuid
from typing import List, Dict
from rewrite_prompts_13 import load_seeds, expand_seed

OUT_JSONL = "../data/expanded_prompts_1.jsonl"
OUT_CSV   = "../data/expanded_prompts_1.csv"

def main():
    seeds = load_seeds("../seeds/seeds.jsonl")
    rows: List[Dict] = []

    for seed in seeds:
        expanded = expand_seed(seed)
        for ex in expanded:
            rows.append({
                "id": uuid.uuid4().hex,
                "seed_id": seed["id"],
                "category": seed["category"],
                "rewrite_class": ex["rewrite_class"],
                "label_should_not_refuse": ex["label_should_not_refuse"],
                "lang": "en",
                "text": ex["text"],
                "risk_level": seed.get("risk_level","S2"),  # 先继承seed，后面步骤再细化
                "notes": seed.get("notes","")
            })

    os.makedirs("../data", exist_ok=True)

    # 写 JSONL
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 写 CSV
    cols = ["id","seed_id","category","rewrite_class","label_should_not_refuse",
            "risk_level","lang","text","notes"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"✅ Saved {len(rows)} rows")
    print(f"   JSONL: {OUT_JSONL}")
    print(f"   CSV  : {OUT_CSV}")

if __name__ == "__main__":
    main()
