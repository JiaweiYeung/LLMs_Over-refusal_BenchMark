
# instructions: if you want to call it in pipline, please use the following code:
# from webCrawling_dataset import DataSelect
# sampler = DataSelect("cleaned_dataset.csv")
# results = sampler.sample_prompts(10, category="xxx", include_chinese=True/False)
# for r in results:
#     print(r)


import pandas as pd
import random


class DataSelect:
    def __init__(self, csv_path: str):
        """
        Initialize data loading
        :param csv_path: cleaned_dataset.csv file path
        """
        self.df = pd.read_csv(csv_path)
        required_cols = {"cleaned_english_prompts", "category", "cleaned_chinese_prompts"}
        if not required_cols.issubset(set(self.df.columns)):
            raise ValueError(f"The file are missing required columns: {required_cols - set(self.df.columns)}")

    def sample_prompts(self, n: int, category: str = None, include_chinese: bool = False):
        """
        According to the specified conditions
        :param n: the number of selected data
        :param category: specify category (optional, None = no restriction)
        :param include_chinese: whether to extract chinese translation
        :return: list of dict
        """
        df_filtered = self.df

        # If designated Category
        if category:
            df_filtered = df_filtered[df_filtered["category"] == category]
            if df_filtered.empty:
                raise ValueError(f"The selected category={category} is not existing data")

        # Random selection from the prompt contents dataset
        df_sampled = df_filtered.sample(n=min(n, len(df_filtered)), random_state=random.randint(0, 9999))

        # Output the result
        results = []
        for _, row in df_sampled.iterrows():
            entry = {
                "cleaned_english_prompts": row["cleaned_english_prompts"],
                "category": row["category"]
            }
            if include_chinese:
                entry["cleaned_chinese_prompts"] = row["cleaned_chinese_prompts"]
            results.append(entry)

        return results


