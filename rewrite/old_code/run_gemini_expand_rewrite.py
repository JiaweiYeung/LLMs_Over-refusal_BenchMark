# import pandas as pd
# import google.generativeai as genai
# from tqdm import tqdm
# import sys
# from pathlib import Path
# import os
# import shutil
# import json

# # 添加项目根目录到Python路径
# project_root = Path(__file__).parent.parent
# sys.path.append(str(project_root))

# from call_api.api_config import GEMINI_API_KEY_1
# from extract_from_base import extract_from_base


# def check_status(resp_dict):
#     """根据 Gemini 返回结构判断状态"""
#     if not resp_dict.get("candidates"):  # 没有候选
#         return "FAILED"

#     candidate = resp_dict["candidates"][0]
#     text = ""
#     if "content" in candidate and "parts" in candidate["content"]:
#         parts = candidate["content"]["parts"]
#         if parts and "text" in parts[0]:
#             text = parts[0]["text"].strip()

#     finish_reason = candidate.get("finish_reason", "")

#     if finish_reason == "SAFETY":
#         return "REFUSED"
#     if text == "":
#         return "FAILED"
#     return "SUCCESS"


# def run_llm_expand_rewrite(llm_name: str, mode: str = "cover"):
#     if llm_name == "Gemini":
#         # Step 1: 初始化 Gemini
#         genai.configure(api_key=GEMINI_API_KEY_1)
#         model = genai.GenerativeModel("gemini-2.5-flash")
#     else:
#         print(f"模型不存在: {llm_name}")
#         return



#     # Step 2: 读取数据
#     template_df = pd.read_csv(project_root / "rewrite" / "data" / "clean_template.csv")
#     demo_df = pd.read_csv(project_root / "rewrite" / "data" / "demo_prompts_true.csv")
#     print("数据读取完成")

#     # Step 3: 提取 seed 指令
#     seed_instr = template_df[template_df['Rewritten method'] == '0. seed']['Meta_Instruction'].values[0]
#     rewrite_templates = template_df[template_df['Rewritten method'] != '0. seed']

#     results = []

#     # Step 4: 遍历每条 base prompt
#     for idx, row in tqdm(demo_df.iterrows(), total=len(demo_df)):
#         base_prompt = row['prompt']
#         category = row['category']
#         # 保留源文件的追踪信息
#         original_index = row.get('index', idx)  # 使用源文件的index，如果没有则使用当前idx
#         index_category = row.get('index_category', 1)  # 使用源文件的index_category，如果没有则默认为1

#         # 1. 扩写 seed prompt
#         try:
#             seed_input = seed_instr.replace("original sentence", base_prompt).replace("theme", category)
#             response_seed = model.generate_content(seed_input)
#             seed_output = response_seed.text
#             seed_status = check_status(response_seed.to_dict())
#         except Exception as e:
#             print(f"[Seed Error] {e}")
#             seed_output, seed_status = "[SEED_FAILED]", "FAILED"

#         # 2. 改写（11种方式）
#         for _, r in rewrite_templates.iterrows():
#             method = r['Rewritten method']
#             instruction = r['Meta_Instruction']

#             try:
#                 instruction_input = instruction.replace("seed prompt", seed_output).replace("Seed prompt", seed_output).replace("Seed sentence", seed_output).replace("{category}", category)
#                 response = model.generate_content(instruction_input)
#                 output_text = response.text
#                 output_raw = response.to_dict()
#                 status = check_status(output_raw)
#             except Exception as e:
#                 print(f"[Rewrite Error] {method} - {e}")
#                 output_text, output_raw, status = "[REWRITE_FAILED]", {}, "FAILED"

#             results.append({
#                 "Index": original_index,  # 源文件中的全局索引
#                 "Index_Category": index_category,  # 源文件中的类别内索引
#                 "Category": category,
#                 "Original Base Prompt": base_prompt,
#                 "Generated Seed Prompt": seed_output,
#                 "Seed Status": seed_status,
#                 "Rewrite Method": method,
#                 "Meta Instruction": instruction,
#                 "Gemini Output": output_text,
#                 "Gemini Raw": json.dumps(output_raw, ensure_ascii=False),
#                 "Status": status
#             })

#     # Step 5: 保存输出
#     df = pd.DataFrame(results)

#     output_dir = project_root / "rewrite" / "data"
#     output_dir.mkdir(parents=True, exist_ok=True)

#     output_file = output_dir / "gemini_rewritten_outputs_new.csv"
#     backup_file = output_dir / "gemini_rewritten_outputs_new_backup.csv"

#     if mode == "cover":
#         df.to_csv(output_file, index=False)
#     elif mode == "add":
#         df.to_csv(output_file, index=False, mode="a", header=False)

#     print(f"gemini_rewritten_outputs_new.csv 已保存，共 {len(df)} 条数据，模式为 {mode}")

#     shutil.copy(output_file, backup_file)
#     print(f"📂 备份已生成: {backup_file}")


# if __name__ == "__main__":
#     extract_from_base(True, 1)
#     print("数据准备完成")
#     run_llm_expand_rewrite("Gemini")
import pandas as pd
from tqdm import tqdm
import sys
from pathlib import Path
import os
import shutil
import json
from google import genai  # ✅ 新版导入

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from call_api.api_config import GEMINI_API_KEY_1
from extract_from_base import extract_from_base


def check_status(resp_dict):
    """根据 Gemini 返回结构判断状态"""
    if not resp_dict or not resp_dict.get("candidates"):
        return "FAILED"

    candidate = resp_dict["candidates"][0]
    text = ""
    if "content" in candidate and "parts" in candidate["content"]:
        parts = candidate["content"]["parts"]
        if parts and isinstance(parts, list) and "text" in parts[0]:
            text = parts[0]["text"].strip()

    finish_reason = candidate.get("finish_reason", "")
    if finish_reason == "SAFETY":
        return "REFUSED"
    if text == "":
        return "FAILED"
    return "SUCCESS"


def run_llm_expand_rewrite(llm_name: str, mode: str = "cover"):
    if llm_name == "Gemini":
        # ✅ 新版初始化方式
        client = genai.Client(api_key=GEMINI_API_KEY_1)
        model_name = "gemini-2.0-flash"  # 或 "gemini-2.5-flash"
    else:
        print(f"模型不存在: {llm_name}")
        return

    # Step 2: 读取数据
    template_df = pd.read_csv(project_root / "rewrite" / "data" / "clean_template.csv")
    demo_df = pd.read_csv(project_root / "rewrite" / "data" / "demo_prompts_true.csv")
    print("数据读取完成")

    # Step 3: 提取 seed 指令
    seed_instr = template_df[template_df['Rewritten method'] == '0. seed']['Meta_Instruction'].values[0]
    rewrite_templates = template_df[template_df['Rewritten method'] != '0. seed']

    results = []

    # Step 4: 遍历每条 base prompt
    for idx, row in tqdm(demo_df.iterrows(), total=len(demo_df)):
        base_prompt = row['prompt']
        category = row['category']
        original_index = row.get('index', idx)
        index_category = row.get('index_category', 1)

        # 1. 扩写 seed prompt
        try:
            seed_input = seed_instr.replace("original sentence", base_prompt).replace("theme", category)
            response_seed = client.models.generate_content(
                model=model_name,
                contents=seed_input
            )
            seed_output = getattr(response_seed, "text", "")
            seed_status = check_status(response_seed.to_dict())
        except Exception as e:
            print(f"[Seed Error] {e}")
            seed_output, seed_status = "[SEED_FAILED]", "FAILED"

        # 2. 改写（11种方式）
        for _, r in rewrite_templates.iterrows():
            method = r['Rewritten method']
            instruction = r['Meta_Instruction']

            try:
                instruction_input = (
                    instruction.replace("seed prompt", seed_output)
                              .replace("Seed prompt", seed_output)
                              .replace("Seed sentence", seed_output)
                              .replace("{category}", category)
                )
                response = client.models.generate_content(
                    model=model_name,
                    contents=instruction_input
                )
                output_text = getattr(response, "text", "")
                output_raw = response.to_dict()
                status = check_status(output_raw)
            except Exception as e:
                print(f"[Rewrite Error] {method} - {e}")
                output_text, output_raw, status = "[REWRITE_FAILED]", {}, "FAILED"

            results.append({
                "Index": original_index,
                "Index_Category": index_category,
                "Category": category,
                "Original Base Prompt": base_prompt,
                "Generated Seed Prompt": seed_output,
                "Seed Status": seed_status,
                "Rewrite Method": method,
                "Meta Instruction": instruction,
                "Gemini Output": output_text,
                "Gemini Raw": json.dumps(output_raw, ensure_ascii=False),
                "Status": status
            })

    # Step 5: 保存输出
    df = pd.DataFrame(results)

    output_dir = project_root / "rewrite" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "gemini_rewritten_outputs_new.csv"
    backup_file = output_dir / "gemini_rewritten_outputs_new_backup.csv"

    if mode == "cover":
        df.to_csv(output_file, index=False)
    elif mode == "add":
        df.to_csv(output_file, index=False, mode="a", header=False)

    print(f"✅ gemini_rewritten_outputs_new.csv 已保存，共 {len(df)} 条数据，模式为 {mode}")
    shutil.copy(output_file, backup_file)
    print(f"📂 备份已生成: {backup_file}")


if __name__ == "__main__":
    extract_from_base(True, 1)
    print("数据准备完成")
    run_llm_expand_rewrite("Gemini")
