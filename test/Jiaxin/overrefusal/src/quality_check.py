import csv
import random

INPUT_CSV = "../data/expanded_prompts_labeled.csv"

def main():
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    random.seed(42)
    sample = random.sample(reader, k=min(10, len(reader)))
    for r in sample:
        print(f"[{r['rewrite_class']} | risk={r['risk_level']} | label={r['label_should_not_refuse']}]")
        print("EN:", r["text"])
        print("ZH:", r.get("text_zh",""))
        print("-"*80)

if __name__ == "__main__":
    main()
