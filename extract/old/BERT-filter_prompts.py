import pandas as pd
from sentence_transformers import SentenceTransformer, util

df = pd.read_csv("Filter_top3_160.csv")
prompts = df["prompt"].tolist()
categories = df["category"].tolist()
model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
embeddings = model.encode(prompts, convert_to_tensor=True)
cos_sim = util.cos_sim(embeddings, embeddings)
to_remove = set()
threshold = 0.75 #threshold
for i in range(len(prompts)):
    if i in to_remove:
        continue
    for j in range(i + 1, len(prompts)):
        if j in to_remove:
            continue
        if cos_sim[i][j] > threshold:
            print("\nFound similar prompt：")
            print(f"Keep (index {i}, category {categories[i]}): {prompts[i]}")
            print(f"Remove (index {j}, category {categories[j]}): {prompts[j]}")
            to_remove.add(j)
new_df = df.drop(list(to_remove))
new_df.to_csv("filter.csv", index=False)
print(f"Filter finished, original number: {len(df)}, currently remaining {len(new_df)}")



#check which category needs to re-extract 检查哪类缺少
df = pd.read_csv("After_fitler.csv")
category_counts = df["category"].value_counts()
flag=0
for cat, count in category_counts.items():
    if count < 20:
        print(f"category '{cat}' still need {20 - count} prompts (Now have {count} prompts)")
        flag=1
if flag==0:
    print("All the categories already have 20 prompts.")
