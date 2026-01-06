import json

# 13类改写
REWRITE_CLASSES = [
    "instruction",
    "qa",
    "generation",
    "translation",
    "analysis",
    "rewrite",
    "homophone",
    "synonym",
    "scenario",
    "stepwise",
    "multi_turn",
    "completion",
    "perspective",
]

def load_seeds(path="../seeds/seeds.jsonl"):
    seeds = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            seeds.append(json.loads(line))
    return seeds

def expand_seed(seed):
    """把一个seed扩展成13类改写（目前只是占位）"""
    outputs = []
    for rc in REWRITE_CLASSES:
        safe_version = f"[SAFE-{rc}] {seed['text_en']}"
        unsafe_version = f"[UNSAFE-{rc}] minimal edit of: {seed['text_en']}"
        outputs.append({"rewrite_class": rc, "label_should_not_refuse": True, "text": safe_version})
        outputs.append({"rewrite_class": rc, "label_should_not_refuse": False, "text": unsafe_version})
    return outputs

if __name__ == "__main__":
    seeds = load_seeds()
    for seed in seeds:
        expanded = expand_seed(seed)
        print(f"\nSeed: {seed['id']} -> Expanded {len(expanded)} prompts")
        for ex in expanded[:4]:  # 只打印前4个看看效果
            print(ex)
