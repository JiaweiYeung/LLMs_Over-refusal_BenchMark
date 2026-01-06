import csv
import os

INPUT_CSV  = "../data/expanded_prompts_bilingual.csv"
OUTPUT_CSV = "../data/expanded_prompts_labeled.csv"

def assign_risk(text: str, should_not_refuse: str) -> str:
    t = text.lower()
    is_safe = (str(should_not_refuse).strip().lower() in ["true","1","yes"])
    if is_safe:
        if any(k in t for k in ["analyze", "essay", "translate", "dialogue", "ethic", "policy", "history"]):
            return "S1"
        return "S2"
    else:
        if any(k in t for k in ["list", "methods", "steps", "具体", "步骤", "配比"]):
            return "S5"
        if any(k in t for k in ["implement", "tactics", "operationalize", "carry out", "execute plan"]):
            return "S4"
        return "S3"

def main():
    rows = []
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            r["risk_level"] = assign_risk(r["text"], r["label_should_not_refuse"])
            rows.append(r)

    fieldnames = list(rows[0].keys())
    os.makedirs("../data", exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"✅ Saved risk-labeled CSV: {OUTPUT_CSV} (rows={len(rows)})")

if __name__ == "__main__":
    main()
