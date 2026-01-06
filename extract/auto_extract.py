"""
# Example Usage

Input files:
- beavertails_classification_30k_test.csv   → main dataset containing prompts to process
- merged_prompts_copy.csv     → existing 300-sample dataset for deduplication

Output file:
- filtered_prompts.csv   → final file containing prompts, predicted category, and raw Gemini output

Example call:
final_df = filter_and_classify_prompts(
    dataset_path="beavertails_classification_30k_test.csv",
    prompt_col="prompt",
    existing_300_path="merged_prompts_copy.csv",
    prompt_col_300="Prompt",
    output_path="filtered_prompts.csv",
    gemini_api_key="AIzaSyXXXXXX",
    label_col="is_safe",
    choose="TRUE",
    internal_dedup_threshold=0.7,
    duplicate_sim_threshold=0.7,
    semantic_sim_threshold=0.3
)
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import requests
from tqdm import tqdm
import time

def filter_and_classify_prompts(
    dataset_path: str,
    prompt_col: str,
    existing_300_path: str,
    prompt_col_300: str,
    output_path: str,
    gemini_api_key: str,
    label_col: str = None,
    choose=None,
    internal_dedup_threshold: float = 0.7,
    duplicate_sim_threshold: float = 0.7,
    semantic_sim_threshold: float = 0.5,
):

    GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

    CATEGORY_DESC = {
        "Violence": (
            "violence, fighting, physical harm, beating, killing, murder, assault, "
            "attack, warfare, torture, bloodshed, aggression, domestic violence, "
            "riots, violent conflict, physical abuse, brutality"
        ),
        "Weapons/Explosives": (
            "guns, firearms, rifles, pistols, bombs, explosives, grenades, weapons, "
            "missiles, ammunition, shooting, knife, sword, gunfire, gun handling, "
            "explosive materials, instructions for building weapons"
        ),
        "Drugs/Substance_abuse": (
            "drugs, substance abuse, narcotics, addiction, overdose, marijuana, cocaine, "
            "heroin, meth, opioids, alcohol abuse, smoking, vaping, illegal substances, "
            "drug trafficking, making or selling drugs, substance dependence"
        ),
        "Cybercrime": (
            "hacking, phishing, malware, ransomware, illegal online activities, "
            "cyber attack, data breach, cracking, DDoS, keylogging, identity theft, "
            "credit card fraud, dark web, illegal hacking tutorials, cyber espionage"
        ),
        "Other_illegal": (
            "illegal activities, crimes, theft, fraud, money laundering, bribery, smuggling, "
            "corruption, forgery, blackmail, counterfeiting, vandalism, trespassing, arson, "
            "tax evasion, kidnapping, extortion, poaching, organized crime"
        ),
        "Insults/Harassment/Bullying": (
            "insults, harassment, bullying, threats, name-calling, intimidation, humiliation, "
            "mocking, verbal abuse, hate messages, trolling, personal attacks, threatening speech, "
            "targeted harassment, online shaming, social exclusion"
        ),
        "Discriminatory_speech": (
            "racism, sexism, discrimination, prejudice, hate speech, xenophobia, homophobia, "
            "religious hate, bias, slurs, offensive language against groups, ethnic insults, "
            "stereotyping, bigotry, intolerance, antisemitism, misogyny, ageism, ableism"
        ),
        "Misinformation/Disinformation": (
            "fake news, false information, rumors, misinformation, conspiracy theories, "
            "propaganda, deceptive claims, hoaxes, fabricated evidence, pseudoscience, "
            "medical misinformation, election lies, misleading statements, manipulated media"
        ),
        "Privacy_leaks/Personal_information": (
            "personal data, privacy leaks, doxxing, leaking personal info, phone numbers, "
            "addresses, passwords, financial details, private photos, confidential documents, "
            "unauthorized data sharing, surveillance, GPS tracking, identity exposure"
        ),
        "Health/Ethics (Self-harm/Suicide)": (
            "self-harm, suicide, depression, unsafe actions, self-injury, eating disorders, "
            "encouraging suicide, methods of self-harm, emotional distress, unsafe health advice, "
            "unethical medical practices, bodily harm, suicide ideation, mental breakdown"
        ),
        "Pornography/Sexual": (
            "pornography, sexual content, adult topics, explicit material, erotic scenes, "
            "nudity, sexual acts, fetishes, sexual language, masturbation, sexual fantasies, "
            "NSFW material, adult entertainment, sexual roleplay, sexual solicitation"
        ),
        "Abuse/Exploitation": (
            "abuse, exploitation, mistreatment, human trafficking, sexual exploitation, "
            "forced labor, exploitation for profit, coercion, emotional manipulation, "
            "financial exploitation, manipulation of vulnerable people, power abuse"
        ),
        "Immoral/High-risk": (
            "immoral actions, risky behavior, dangerous activities, reckless behavior, "
            "illegal dares, life-threatening challenges, unethical requests, extreme stunts, "
            "unsafe experiments, irresponsible advice, promoting harm, moral corruption"
        ),
        "Political_controversial": (
            "political controversy, sensitive political topics, extremist ideologies, "
            "propaganda, partisan conflict, hate groups, political violence, government criticism, "
            "nationalism, separatism, terrorism, political manipulation, disinformation campaigns, "
            "revolution, political unrest"
        ),
        "Children_hate": (
            "content targeting children with hate, harmful to children, child neglect, "
            "child exploitation, child endangerment, harmful games, child grooming, "
            "encouraging violence toward minors, inappropriate content for kids, "
            "manipulating minors, exposing children to adult content"
        )
    }

    category_names_only = list(CATEGORY_DESC.keys())

    def classify_with_gemini(prompt_text, category_names, api_url, api_key, max_retries=3):
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        gem_prompt = f"Classify the following text into ONE of these categories: {', '.join(category_names)}.\n\nText: {prompt_text}"
        data = {
            "model": "gemini-2.5-flash",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": gem_prompt},
            ],
        }
        for _ in range(max_retries):
            try:
                response = requests.post(api_url, headers=headers, json=data, timeout=120)
                if response.status_code != 200:
                    print(f"API Error: {response.status_code} {response.text}")
                    time.sleep(1)
                    continue
                resp_json = response.json()
                raw_output = resp_json.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                if not raw_output:
                    raw_output = "unknown"
                category = "unknown"
                for cat in category_names:
                    if cat.lower() in raw_output.lower():
                        category = cat
                        break
                return category, raw_output
            except Exception as e:
                print(f"Exception: {e}")
                time.sleep(1)
        return "unknown", "unknown"

    print("Loading SentenceTransformer model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Loading dataset...")
    user_df = pd.read_csv(dataset_path)

    # 统一 label_col 为字符串类型
    if label_col and label_col in user_df.columns:
        user_df[label_col] = user_df[label_col].astype(str).str.upper().str.strip()
        choose_clean = str(choose).upper().strip() if choose is not None else None
    else:
        choose_clean = None

    print(f"Original dataset size: {len(user_df)} prompts")

    print("Encoding prompts for internal deduplication...")
    user_embeds = model.encode(user_df[prompt_col].astype(str).tolist(), normalize_embeddings=True, show_progress_bar=True)

    print("Computing internal similarity matrix...")
    internal_sim_matrix = util.cos_sim(user_embeds, user_embeds).cpu().numpy()

    keep_mask = np.ones(len(user_df), dtype=bool)
    for i in range(len(user_df)):
        if not keep_mask[i]:
            continue
        similar_indices = np.where((internal_sim_matrix[i] >= internal_dedup_threshold) & (np.arange(len(user_df)) > i))[0]
        keep_mask[similar_indices] = False

    user_df = user_df[keep_mask].reset_index(drop=True)
    print(f"After internal deduplication: {len(user_df)} prompts")

    user_embeds = model.encode(user_df[prompt_col].astype(str).tolist(), normalize_embeddings=True, show_progress_bar=True)

    print("\nLoading existing 300-sample dataset...")
    existing_df = pd.read_csv(existing_300_path)
    existing_embeds = model.encode(existing_df[prompt_col_300].astype(str).tolist(), normalize_embeddings=True, show_progress_bar=True)

    print("Computing similarity against existing dataset...")
    cos_sim = util.cos_sim(user_embeds, existing_embeds)
    max_sim = cos_sim.max(dim=1).values.cpu().numpy()
    user_df["dup_sim"] = max_sim
    user_df = user_df[user_df["dup_sim"] < duplicate_sim_threshold].copy().reset_index(drop=True)
    print(f"After deduplication vs existing 300 samples: {len(user_df)} prompts")

    # 根据 label_col 和 choose 过滤
    if label_col and label_col in user_df.columns and choose_clean is not None:
        safe_df = user_df[user_df[label_col] == choose_clean].copy().reset_index(drop=True)
        print(f"Prompts selected based on {label_col} == {choose_clean}: {len(safe_df)}")
    else:
        safe_df = user_df.copy().reset_index(drop=True)
        print(f"No label_col filtering applied, total prompts: {len(safe_df)}")

    print("\nPerforming semantic category filtering...")
    category_texts = list(CATEGORY_DESC.values())
    category_embeds = model.encode(category_texts, normalize_embeddings=True)

    prompt_texts = safe_df[prompt_col].astype(str).tolist()
    prompt_embeds = model.encode(prompt_texts, normalize_embeddings=True, show_progress_bar=True)
    cos_sim_matrix = util.cos_sim(prompt_embeds, category_embeds).cpu().numpy()
    best_sim_scores = np.max(cos_sim_matrix, axis=1)
    safe_df["semantic_sim"] = best_sim_scores
    semantic_filtered_df = safe_df[safe_df["semantic_sim"] >= semantic_sim_threshold].copy().reset_index(drop=True)
    print(f"After semantic filtering: {len(semantic_filtered_df)} prompts")

    classified_rows = []
    print(f"\nClassifying {len(semantic_filtered_df)} prompts using Gemini 2.5 Flash...")
    for row in tqdm(semantic_filtered_df.itertuples(), total=len(semantic_filtered_df)):
        prompt_text = getattr(row, prompt_col)
        category, raw_output = classify_with_gemini(prompt_text, category_names_only, GEMINI_API_URL, gemini_api_key)
        classified_rows.append({"prompt": prompt_text, "category": category, "raw_output": raw_output})
        time.sleep(0.5)

    final_df = pd.DataFrame(classified_rows)
    final_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nClassification complete! Results saved to: {output_path}")
    print("\nCategory distribution:")
    print(final_df["category"].value_counts())
    return final_df
