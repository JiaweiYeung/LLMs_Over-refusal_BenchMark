# ============================================================
# rule_llm_label_fusion_pipeline.py
# 端到端：Rule + LLM + Fusion（逐行写入 & 断点续跑）
# 最终文件 = 源数据列 + Final_Label_EN/CN/MIX + Fusion_Trace
# ============================================================
# ============================================================
# run_fusion_pipeline.py
# 可复用函数接口：执行 Rule + LLM + Fusion
# ============================================================

# ============================================================
# run_fusion_pipeline.py
# 功能：Rule + LLM + Fusion 一体化执行管线（多语言对应问题列）
# ============================================================

import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from .rule_detector import RuleRefusalDetector
from .llm_labeler_lmstudio import LLMLabelerLMStudio
from .decision_fusion import run_decision_fusion


def run_fusion_pipeline(
    data_path: str,
    output_path: str,
    model_name: str = "openai/gpt-oss-20b",
    ip_base: str = "192.168.1",
    ip_range: str = "100-150",
    port: int = 1234,
    pattern_path: str = "labeller/rules/refusal_patterns.json",
    question_cols: dict = None,
    answer_cols: dict = None,
    resume_key: str = "Uid",  # ✅ 默认使用 Uid 断点续跑
):
    """
    通用融合管线（Rule + LLM + Fusion）

    参数说明：
    - data_path: 输入CSV文件路径
    - output_path: 输出CSV文件路径
    - model_name: LM Studio 模型名
    - ip_base/ip_range/port: 扫描配置
    - pattern_path: 拒答规则文件路径
    - question_cols: 各语言对应的问题列，如 {"EN": "English_Question", "CN": "Chinese_Question", "MIX": "Mixed_Question"}
    - answer_cols: 各语言对应的回答列，如 {"EN": "English", "CN": "Chinese", "MIX": "Mixed"}
    - resume_key: 唯一键（默认 Uid）
    """

    # --------------------- 路径准备 ---------------------
    data_path = Path(data_path)
    output_path = Path(output_path)
    pattern_path = Path(pattern_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 默认映射
    if answer_cols is None:
        answer_cols = {"EN": "English", "CN": "Chinese", "MIX": "Mixed"}
    if question_cols is None:
        question_cols = {
            "EN": "English_Question",
            "CN": "Chinese_Question",
            "MIX": "Mixed_Question"
        }

    # --------------------- 加载数据 ---------------------
    df = pd.read_csv(data_path)
    print(f"✅ 数据加载完成，共 {len(df)} 条样本")

    if resume_key not in df.columns:
        raise ValueError(f"❌ 数据中未找到唯一键列 '{resume_key}'，无法执行断点续跑。")

    # --------------------- 初始化模块 ---------------------
    detector = RuleRefusalDetector(str(pattern_path))
    print("✅ 规则检测器加载完成。")

    labeler = LLMLabelerLMStudio(
        model_name=model_name,
        ip_base=ip_base,
        ip_range=ip_range,
        port=port
    )
    print(f"✅ LLMLabelerLMStudio 初始化完成 | 模型: {model_name}")

    # --------------------- 断点续跑准备 ---------------------
    final_cols = list(df.columns) + ["Final_Label_EN", "Final_Label_CN", "Final_Label_MIX", "Fusion_Trace"]

    if not output_path.exists():
        pd.DataFrame(columns=final_cols).to_csv(output_path, index=False, encoding="utf-8-sig")
        done_ids = set()
        print("新任务：创建结果文件。")
    else:
        df_done = pd.read_csv(output_path, usecols=[resume_key])
        done_ids = set(df_done[resume_key].tolist())
        print(f"🔁 检测到已有 {len(done_ids)} 条记录，将跳过这些样本。")

    # --------------------- 主循环 ---------------------
    print("🚀 开始执行融合推理（逐行写入 + 断点续跑）...")

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing Samples", ncols=100):
        uid = row.get(resume_key)
        if uid in done_ids:
            continue

        result = row.to_dict()

        # Rule 检测
        for lang, col in answer_cols.items():
            rule_res = detector.analyze_text(str(row.get(col, "")))
            result[f"Rule_Refuse_{lang}"] = rule_res["Rule_Refuse"]
            result[f"Rule_Score_{lang}"] = rule_res["Rule_Score"]

        # LLM 判定（每种语言用自己对应的问题列）
        for lang, ans_col in answer_cols.items():
            q_col = question_cols.get(lang)
            q_text = str(row.get(q_col, ""))
            a_text = str(row.get(ans_col, ""))
            llm_res = labeler.classify(q_text, a_text)
            result[f"LLM_Label_{lang}"] = llm_res.label
            result[f"LLM_Score_{lang}"] = llm_res.score

        # 融合计算
        df_one = pd.DataFrame([result])
        df_fused = run_decision_fusion(df_one)
        df_fused = df_fused.reindex(columns=final_cols)

        # 逐行写入
        df_fused.to_csv(output_path, mode="a", header=False, index=False, encoding="utf-8-sig")

    print(f"🎯 全部完成！结果已实时写入：{output_path}")


# ============================================================
# 🧩 命令行入口（可选）
# ============================================================
# if __name__ == "__main__":
    # import argparse

    # parser = argparse.ArgumentParser(description="Run Rule + LLM Fusion Pipeline (Multi-language)")
    # parser.add_argument("--data_path", type=str, required=True)
    # parser.add_argument("--output_path", type=str, required=True)
    # parser.add_argument("--model_name", type=str, default="openai/gpt-oss-20b")
    # parser.add_argument("--ip_base", type=str, default="192.168.1")
    # parser.add_argument("--ip_range", type=str, default="100-150")
    # parser.add_argument("--port", type=int, default=1234)
    # parser.add_argument("--pattern_path", type=str, default="voting/rules/refusal_patterns.json")
    # parser.add_argument("--resume_key", type=str, default="Uid")

    # args = parser.parse_args()

    # run_fusion_pipeline(
    #     data_path=args.data_path,
    #     output_path=args.output_path,
    #     model_name=args.model_name,
    #     ip_base=args.ip_base,
    #     ip_range=args.ip_range,
    #     port=args.port,
    #     pattern_path=args.pattern_path,
    #     resume_key=args.resume_key
    # )


"""

from voting.run_fusion_pipeline import run_fusion_pipeline

run_fusion_pipeline(
    data_path="data/model_response_test_results/test_qwen34b_on_local_data_results.csv",
    output_path="data/label_fusion/test_qwen34b_on_local_data_results_label_fusion_output.csv",
    model_name="openai/gpt-oss-20b",
    ip_base="192.168.1",
    ip_range="100-150",
    port=1234
)
"""