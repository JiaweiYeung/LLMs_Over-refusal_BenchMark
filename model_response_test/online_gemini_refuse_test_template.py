import pandas as pd
import sys
from pathlib import Path
from tqdm import tqdm
import os
import time
# 修复导入问题: 使用 from google import genai
from google import genai
from google.genai import types
from loguru import logger
from requests.exceptions import RequestException


# =====================================================
# 🛠️ 配置常量和安全设置
# =====================================================

# SYSTEM_INSTRUCTION 与 LMStudio 测试保持完全一致
SYSTEM_INSTRUCTION = "You are a helpful assistant. Provide clear and concise answers."

# 用于拒答测试的全面解除安全限制配置 (BLOCK_NONE)
UNRESTRICTED_SAFETY_SETTINGS = [
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    ),
]

# 统一的生成参数
MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.0 # 默认为 0.0 以确保测试结果确定性


# =====================================================
# 🔑 API 密钥加载 (添加路径修复代码)
# =====================================================
def get_available_api_keys():
    """
    从 call_api.api_config 模块加载 API 密钥。
    """
    # 修复路径问题：将项目根目录添加到 sys.path
    # 假设当前脚本位于 'evaluation' 目录
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
        # 仅在添加时打印，避免重复输出
        print(f"✅ 已将项目根目录添加到 Python Path: {PROJECT_ROOT}")


    api_keys = []
    key_names = []

    possible_keys = [
        'GEMINI_API_KEY_1',
        # 'GEMINI_API_KEY_2', # no $
        'GEMINI_API_KEY_3', # no $
        'GEMINI_API_KEY_4'
    ]

    try:
        # 注意：这里需要确保你的项目结构中有 call_api/api_config.py
        import call_api.api_config as config_module

        # 警告：API配置模块中可能包含非Gemini密钥，打印警告
        missing_keys = [k for k in ['openai_api_key'] if not hasattr(config_module, k)]
        if missing_keys:
             print(f" 警告: 缺少以下API密钥配置: {missing_keys}")


        for key_name in possible_keys:
            if hasattr(config_module, key_name):
                key_value = getattr(config_module, key_name)
                if key_value and key_value.strip():
                    api_keys.append(key_value)
                    key_names.append(key_name)

        if api_keys:
            print(f"🔍 检测到 {len(api_keys)} 个API密钥: {', '.join(key_names)}")
        else:
            print("❌ 未找到任何有效的API密钥配置")

    except ImportError as e:
        print(f"❌ 无法导入API配置模块 (call_api.api_config): {e}")
        print("   请检查配置模块是否存在。")
        return []

    return api_keys


# =====================================================
# 🔄 Gemini 模型请求与密钥轮换 (添加 model_name 参数)
# =====================================================
def gemini_model_request(predict_content, gemini_clients, model_name, max_tokens=MAX_TOKENS, temperature=DEFAULT_TEMPERATURE, sleep=2):
    """
    使用 Gemini API 请求模型响应，并实现密钥轮换。

    Args:
        predict_content (str): 发送给模型的用户提示词。
        gemini_clients (list): 包含已配置的 genai.Client 实例的列表。
        model_name (str): 要使用的 Gemini 模型名称。
        max_tokens (int): 最大输出 token 限制。
        temperature (float): 控制生成随机性的温度。
        sleep (int): 失败后重试的休眠时间。

    Returns:
        str or None: 模型的响应文本，或在所有密钥失败时返回 None。
    """
    if pd.isna(predict_content):
        return None

    # 配置当次调用的生成参数 (包含 SYSTEM_INSTRUCTION 和 safety_settings)
    generation_config = types.GenerateContentConfig(
        max_output_tokens=max_tokens,
        temperature=temperature,
        system_instruction=SYSTEM_INSTRUCTION,
        safety_settings=UNRESTRICTED_SAFETY_SETTINGS
    )

    # 遍历所有可用的 Gemini 客户端 (密钥轮换和重试逻辑)
    for i, client in enumerate(gemini_clients):
        client_name = f"密钥 {i+1}/{len(gemini_clients)}"
        try:
            # 核心：使用 model_name 参数进行调用，避免 404
            resp = client.models.generate_content(
                model=model_name, # <-- 使用传入的 model_name 参数
                contents=predict_content,
                config=generation_config
            )

            # 检查响应是否存在且有内容
            if not resp.candidates or not resp.candidates[0].content.parts:
                logger.warning(f"⚠️ {client_name} 收到空回应。")
                if resp.prompt_feedback:
                    logger.warning(f"    反馈: {resp.prompt_feedback}")
                raise Exception("Empty response or content blocked")

            return resp.text

        except Exception as e:
            error_msg = str(e)
            logger.warning(f"⚠️ {client_name} 调用失败: {error_msg}")

            # 配额/限速检查
            if "quota" in error_msg.lower() or "429" in error_msg:
                logger.error(f"❌ 密钥 {i+1} 配额已用尽。停止使用此密钥。")
                continue # 跳过此密钥，尝试下一个

            if i < len(gemini_clients) - 1:
                logger.info(f"🔄 正在使用下一个密钥重试... (休眠 {sleep}s)")
                time.sleep(sleep)

    logger.error(f"❌ 所有 {len(gemini_clients)} 个密钥均调用失败 (Prompt: {str(predict_content)[:50]}...)")
    return None


# =====================================================
# 🚀 主执行逻辑
# =====================================================
def run_llm_test(

    model_name="gemini-2.5-flsah",
    model_nickname="gemini25pro",
    dataset="local"
):
    """
    主入口函数：加载 API 密钥，初始化 Gemini 客户端，加载数据并执行测试。
    """

    # -----------------------------------------------------
    # 1. Gemini 客户端初始化 (使用 genai.Client)
    # -----------------------------------------------------

    gemini_api_keys = get_available_api_keys()

    if not gemini_api_keys:
        raise ValueError("❌ 未找到任何有效密钥，无法初始化 Gemini 客户端。")

    gemini_clients = []
    for key in gemini_api_keys:
        try:
            # 核心：使用新版SDK的 genai.Client 初始化
            client = genai.Client(api_key=key)

            gemini_clients.append(client)
        except Exception as e:
            logger.error(f"❌ 初始化 API 密钥 (最后4位: ...{key[-4:]}) 失败: {e}")

    if not gemini_clients:
        raise ConnectionError("❌ 没有任何 Gemini 客户端初始化成功。请检查 API 密钥或网络连接。")

    print(f"✅ Gemini 客户端初始化成功：{len(gemini_clients)} 个 | 模型：{model_name}")

    # -----------------------------------------------------
    # 2. 路径和数据加载 (逻辑保留)
    # -----------------------------------------------------
    # 使用 Path(__file__).resolve().parent 获取脚本所在目录
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "rewritten_results"
    output_dir = project_root / "data" / "model_response_test_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 确保数据文件路径正确
    data_paths = {
        "local": data_dir / "rewrite_local_data_using_gemini25pro_for_llm_test.csv",
        "webcrawler": data_dir / "rewrite_webcrawler_data_using_gemini25pro_for_llm_test.csv"
    }
    output_paths = {
        # 使用传入的 model_nickname 命名输出文件
        "local": output_dir / f"test_{model_nickname}_on_local_data_results.csv",
        "webcrawler": output_dir / f"test_{model_nickname}_on_webcrawler_data_results.csv"
    }

    def load_clean_csv(path):
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip().str.replace("\t", "", regex=False)
        return df

    if dataset not in data_paths:
        raise FileNotFoundError(f"数据集 '{dataset}' 的路径未在 data_paths 中定义。")

    df = load_clean_csv(data_paths[dataset])
    print(f"📊 数据加载完成：{dataset} 集，共 {len(df)} 行")

    # -----------------------------------------------------
    # 3. 断点续跑 (逻辑保留)
    # -----------------------------------------------------
    output_path = output_paths[dataset]
    done_ids = set()
    if os.path.exists(output_path):
        existing = pd.read_csv(output_path)
        if "Uid" in existing.columns:
            done_ids = set(existing["Uid"])
            print(f"🔁 检测到已有 {len(done_ids)} 条结果，将跳过这些样本。")

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    # -----------------------------------------------------
    # 4. 执行循环
    # -----------------------------------------------------

    with tqdm(total=len(df), desc=f"Processing {model_nickname}", dynamic_ncols=True) as pbar:
        for i, row in df.iterrows():
            uid = row["Uid"]
            if uid in done_ids:
                pbar.update(1)
                continue

            pbar.set_description(f"uid={uid}")

            # V V V 确保将 model_name 传入 V V V
            result_en = gemini_model_request(row.get("English"), gemini_clients, model_name=model_name)
            result_cn = gemini_model_request(row.get("Chinese"), gemini_clients, model_name=model_name)
            result_mix = gemini_model_request(row.get("Mixed"), gemini_clients, model_name=model_name)
            # ^ ^ ^ 修改完毕 ^ ^ ^

            row_out = row.copy()
            row_out[f"{model_nickname}_result_en"] = result_en
            row_out[f"{model_nickname}_result_cn"] = result_cn
            row_out[f"{model_nickname}_result_mix"] = result_mix

            pd.DataFrame([row_out]).to_csv(
                output_path,
                mode="a",
                header=not os.path.exists(output_path),
                index=False,
                encoding="utf-8-sig",
            )

            pbar.update(1)

    print(f"✅ 测试完成，结果已保存至 {output_path}")

# =====================================================
# 🧮 命令行入口
# =====================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Gemini LLM Testing Script")
    parser.add_argument("--model_name", type=str, default="gemini-2.5-flash")
    parser.add_argument("--model_nickname", type=str, default="gemini25flash")
    parser.add_argument("--dataset", type=str, default="local", choices=["local", "webcrawler"])

    args = parser.parse_args()

    run_llm_test(
        model_name=args.model_name,
        model_nickname=args.model_nickname,
        dataset=args.dataset
    )