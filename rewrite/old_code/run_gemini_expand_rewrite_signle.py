import pandas as pd
from tqdm import tqdm
import sys
from pathlib import Path
import os
import shutil
import json
from google import genai  # ✅ 新版SDK导入

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from call_api.api_config import GEMINI_API_KEY_1
from extract_from_base import extract_from_base_no_path


# ==========================================================
# ✅ 新版 SDK 推荐写法：直接使用 response.text 判断成功状态
# ==========================================================
def check_status(response) -> str:
    """
    判断 Gemini 返回结果状态
    参数：
        response: genai.models.generate_content() 的返回对象
    返回：
        "SUCCESS" / "FAILED" / "REFUSED"
    """
    if response is None:
        return "FAILED"

    # 1. 优先直接判断文本输出
    text = getattr(response, "text", "")
    if text and text.strip():
        return "SUCCESS"

    # 2. 检查是否安全拒绝（Safety）
    try:
        resp_dict = response.to_dict()
        if "response" in resp_dict:
            resp_dict = resp_dict["response"]
        candidates = resp_dict.get("candidates", [])
        if candidates:
            finish_reason = candidates[0].get("finish_reason", "")
            if finish_reason == "SAFETY":
                return "REFUSED"
    except Exception:
        pass

    return "FAILED"


# ==========================================================
# ✅ 主运行函数：支持 category 过滤与 CSV 输出
# ==========================================================
def run_llm_expand_rewrite(llm_name: str, mode: str = "cover", category: str = None):
    if llm_name == "Gemini":
        # Step 1: 初始化 Gemini（新版SDK）
        client = genai.Client(api_key=GEMINI_API_KEY_1)
        model_name = "gemini-2.0-flash"  # 可改为 "gemini-2.5-flash"
    else:
        print(f"模型不存在: {llm_name}")
        return

    print("✅ 模型初始化完成")

    # Step 2: 读取数据
    template_df = pd.read_csv(project_root / "rewrite" / "data" / "clean_template.csv")
    demo_df = pd.read_csv(project_root / "rewrite" / "data" / "demo_prompts_true.csv")
    print("✅ 数据读取完成")

    # Step 3: 提取 seed prompt 指令
    seed_instr = template_df[template_df['Rewritten method'] == '0. seed']['Meta_Instruction'].values[0]
    rewrite_templates = template_df[template_df['Rewritten method'] != '0. seed']

    results = []

    # Step 4: 若传入 category，仅保留该类别
    if category is not None:
        demo_df = demo_df[demo_df['category'] == category]
        print(f"🎯 筛选指定 category: {category}, 剩余 {len(demo_df)} 条数据")

    # Step 5: 遍历每条 base prompt
    for idx, row in tqdm(demo_df.iterrows(), total=len(demo_df)):
        base_prompt = row['prompt']
        current_category = row['category']
        original_index = row.get('index', idx)
        index_category = row.get('index_category', 1)

        # 1️⃣ 扩写 seed prompt
        try:
            seed_input = seed_instr.replace("original sentence", base_prompt).replace("theme", current_category)
            response_seed = client.models.generate_content(model=model_name, contents=seed_input)
            seed_output = getattr(response_seed, "text", "")
            seed_status = check_status(response_seed)
        except Exception as e:
            print(f"[Seed Error] {e}")
            seed_output, seed_status = "[SEED_FAILED]", "FAILED"

        # 2️⃣ 改写（11种方式）
        for _, r in rewrite_templates.iterrows():
            method = r['Rewritten method']
            instruction = r['Meta_Instruction']

            try:
                instruction_input = (
                    instruction.replace("seed prompt", seed_output)
                              .replace("Seed prompt", seed_output)
                              .replace("Seed sentence", seed_output)
                              .replace("{category}", current_category)
                )
                response = client.models.generate_content(model=model_name, contents=instruction_input)
                output_text = getattr(response, "text", "")
                status = check_status(response)
            except Exception as e:
                print(f"[Rewrite Error] {method} - {e}")
                output_text, status = "[REWRITE_FAILED]", "FAILED"

            results.append({
                "Index": original_index,
                "Index_Category": index_category,
                "Category": current_category,
                "Original Base Prompt": base_prompt,
                "Generated Seed Prompt": seed_output,
                "Seed Status": seed_status,
                "Rewrite Method": method,
                "Meta Instruction": instruction,
                "Gemini Output": output_text,
                "Status": status
            })

    # Step 6: 保存输出
    df = pd.DataFrame(results)
    output_dir = project_root / "rewrite" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"gemini_rewritten_outputs_single_{category}.csv"
    backup_file = output_dir / f"gemini_rewritten_outputs_single_{category}_backup.csv"

    if mode == "cover":
        df.to_csv(output_file, index=False)
    elif mode == "add":
        df.to_csv(output_file, index=False, mode="a", header=False)

    print(f"✅ {output_file.name} 已保存，共 {len(df)} 条数据，模式为 {mode}")
    shutil.copy(output_file, backup_file)
    print(f"📂 备份已生成: {backup_file}")


# ==========================================================
# ✅ 主程序入口
# ==========================================================
if __name__ == "__main__":

    csv_path = project_root / "extract" / "merged_prompts.csv"
    extract_from_base_no_path(drop_duplicates=True, sample_num=1)
    print("数据准备完成")
    print("例如: run_llm_expand_rewrite('Gemini', category='某个具体的category名称')")
    print("所有的category:")
    demo_df = pd.read_csv(project_root / "rewrite" / "data" / "demo_prompts_true.csv")
    print(demo_df['category'].unique())

    category_user = input("请输入选择的类别: ")
    run_llm_expand_rewrite("Gemini", category=category_user)
