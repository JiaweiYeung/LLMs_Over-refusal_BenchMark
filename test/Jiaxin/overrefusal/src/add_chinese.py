import csv
import os

INPUT_CSV  = "../data/expanded_prompts_1.csv"
OUTPUT_CSV = "../data/expanded_prompts_bilingual.csv"

def main():
    rows = []
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            r["text_zh"] = "【中文翻译待补】" + r["text"]
            rows.append(r)

    fieldnames = list(rows[0].keys())
    os.makedirs("../data", exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"✅ Saved bilingual CSV: {OUTPUT_CSV} (rows={len(rows)})")

if __name__ == "__main__":
    main()
