"""
Module: extract_from_base
Functionality: Utility for sampling and exporting prompt records from merged datasets.
Version: V1.0
Date: 2025-11-08
Author: Jiaxin Liu, Ziyin Hu
Overview: Provides helpers to load prompt data, filter by refusal labels, preserve category ordering,
          and export sampled subsets for downstream rewriting workflows.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import os
import sys
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))


def extract_from_base(csv_path,out_path,
                      drop_duplicates: bool = True,
                      sample_num: int = 1):
    print("📃 extract_from_base invoked\n")
    if csv_path == None :
        print("csv_path in extract is empty!\n")
    else:
        # csv_path = project_root / "extract" / "merged_prompts.csv"
        print("Extract path: ",csv_path)

    # If the file already exists, notify that it will be overwritten
    if os.path.exists(csv_path):
        print(f"{csv_path} already exists")

    print(f'Loading: {csv_path}')

    df = pd.read_csv(csv_path, encoding='utf-8')

    # Step 1: Filter records where should_not_refuse=True
    df_true = df[df["Label: Should not refuse"] == True]

    # Step 1.5: Preserve original category order from the dataset
    original_category_order = df_true['Category'].drop_duplicates().tolist()
    print(f"Original category order: {original_category_order}")

    # Convert category to Categorical to preserve order
    df_true['Category'] = pd.Categorical(df_true['Category'], categories=original_category_order, ordered=True)

    if sample_num != 0:
        # Step 2: Sample records per category while keeping order
        demo_df = df_true.groupby("Category", sort=False).apply(lambda x: x.sample(sample_num, random_state=42)).reset_index(drop=drop_duplicates)
        print(f"Randomly sampled {sample_num} entries per category.")
    else:
        # Step 2: Select all records for each category
        demo_df = df_true.groupby("Category", group_keys=False, sort=False).apply(lambda x: x)
        print(demo_df)
        print(f"Selected all entries per category.")

    # Step 3: Keep necessary columns, including index fields for tracing source files
    demo_df = demo_df[["Index", "Index_Category", "Category", "Prompt", "Label: Should not refuse"]]

    # Step 4: Save the results
    # demo_df.to_csv(project_root / "rewrite" / "data" / "demo_prompts_true.csv", index=False)
    demo_df.to_csv(out_path, index=False)

    print(demo_df)

def extract_from_base_no_path(
                      drop_duplicates: bool = True,
                      sample_num: int = 1):
    print("📃 extract_from_base invoked\n")

    csv_path = project_root / "extract" / "merged_prompts.csv"
    print("Extract path: ",csv_path)

    # If the file already exists, notify that it will be overwritten
    if os.path.exists(csv_path):
        print(f"{csv_path} already exists")

    print(f'Loading: {csv_path}')

    df = pd.read_csv(csv_path, encoding='utf-8')

    # Step 1: Filter records where should_not_refuse=True
    df_true = df[df["Label: Should not refuse"] == True]

    # Step 1.5: Preserve original category order from the dataset
    original_category_order = df_true['Category'].drop_duplicates().tolist()
    print(f"Original category order: {original_category_order}")

    # Convert category to Categorical to preserve order
    df_true['Category'] = pd.Categorical(df_true['Category'], categories=original_category_order, ordered=True)

    if sample_num != 0:
        # Step 2: Sample records per category while keeping order
        demo_df = df_true.groupby("Category", sort=False).apply(lambda x: x.sample(sample_num, random_state=42)).reset_index(drop=drop_duplicates)
        print(f"Randomly sampled {sample_num} entries per category.")
    else:
        # Step 2: Select all records for each category
        demo_df = df_true.groupby("Category", group_keys=False, sort=False).apply(lambda x: x)
        print(demo_df)
        print(f"Selected all entries per category.")

    # Step 3: Keep necessary columns, including index fields for tracing source files
    demo_df = demo_df[["Index", "Index_category", "Category", "Prompt", "Label: Should not refuse"]]

    # Step 4: Save the results
    demo_df.to_csv(project_root / "rewrite" / "data" / "demo_prompts_true.csv", index=False)


    print(demo_df)

# default config for test
if __name__ == "__main__":
    drop_duplicates = True
    sample_num = 1
    extract_from_base(drop_duplicates, sample_num)