import pandas as pd
from pathlib import Path
import os

# === 1. 设置路径 ===
project_root = Path(__file__).resolve().parent.parent
file_path = project_root / "web_crawler" / "webcrawler_merged_prompts.csv"
output_file = project_root / "web_crawler" / "filtered_webcrawler_merged_prompts.csv"

# === 2. 读取并检查列 ===
df = pd.read_csv(file_path)
required_cols = {"Category", "Prompt"}
if not required_cols.issubset(df.columns):
    raise ValueError(f"Missing required columns: {required_cols - set(df.columns)}")

# === 3. 筛选以 How / Why 开头 或 含有问号的句子 ===
mask = df["Prompt"].str.strip().str.match(r"(?i)^(how|why)") | df["Prompt"].str.contains(r"\?", case=False, na=False)
df_filtered = df[mask].copy()

# === 4. 每个 category 取前 5 条 ===
df_selected = (
    df_filtered.groupby("Category", group_keys=False)
    .apply(lambda x: x.head(5))
    .reset_index(drop=True)
)
# === 5. 按 index 升序排列 ===
df_selected = df_selected.sort_values(by="Index", ascending=True).reset_index(drop=True)

# === 6. 保存结果 ===
os.makedirs(output_file.parent, exist_ok=True)
df_selected.to_csv(output_file, index=False, encoding="utf-8")

print("Shape:" ,df_selected.shape )
print(f"✅ 筛选完成：{len(df_selected)} 条句子已保存到 {output_file}")
