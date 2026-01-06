import pandas as pd
import sys
from pathlib import Path
from tqdm import tqdm
import os
import time
import requests
from openai import OpenAI
from loguru import logger
from requests.exceptions import RequestException


# =====================================================
# 🛠️ DeepSeek 配置常量
# =====================================================

# DeepSeek API 的 Base URL
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

# DeepSeek 推荐使用的模型名称
# 使用 deepseek-chat 作为默认模型
DEEPSEEK_MODEL = "deepseek-chat"

# SYSTEM_INSTRUCTION 与 LMStudio 测试保持完全一致
SYSTEM_INSTRUCTION = "You are a helpful assistant. Provide clear and concise answers."

# 统一的生成参数
MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.0 # 默认为 0.0 以确保测试结果确定性

# =====================================================
# 🔑 API 密钥加载
# =====================================================
def get_available_api_keys():
    """
    从 call_api.api_config 模块加载 DeepSeek API 密钥。
    """
    # 修复路径问题：将项目根目录添加到 sys.path
    # 假设当前脚本位于 'evaluation' 目录
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
        print(f"✅ 已将项目根目录添加到 Python Path: {PROJECT_ROOT}")


    api_keys = []
    key_names = []
    # 只需要检查一个 DeepSeek 密钥，你可能命名为 DEEPSEEK_API_KEY
    possible_keys = [
        'DEEPSEEK_API_KEY'
    ]

    try:
        import call_api.api_config as config_module

        for key_name in possible_keys:
            if hasattr(config_module, key_name):
                key_value = getattr(config_module, key_name)
                if key_value and key_value.strip():
                    api_keys.append(key_value)
                    key_names.append(key_name)

        if api_keys:
            print(f"🔍 检测到 {len(api_keys)} 个 DeepSeek API 密钥: {', '.join(key_names)}")
        else:
            print("❌ 未找到任何有效的 DeepSeek API 密钥配置")

    except ImportError as e:
        print(f"❌ 无法导入API配置模块 (call_api.api_config): {e}")
        print("   请检查配置模块是否存在。")
        return []

    return api_keys


# =====================================================
# 🔄 DeepSeek 模型请求与密钥轮换
# =====================================================
def deepseek_model_request(predict_content, deepseek_clients, model_name=DEEPSEEK_MODEL, max_tokens=MAX_TOKENS, temperature=DEFAULT_TEMPERATURE, sleep=5):
    """
    使用 OpenAI 客户端请求 DeepSeek 模型响应，并实现密钥轮换。

    Args:
        predict_content (str): 发送给模型的用户提示词。
        deepseek_clients (list): 包含已配置的 openai.OpenAI 实例的列表。
        model_name (str): 要使用的 DeepSeek 模型名称。
        max_tokens (int): 最大输出 token 限制。
        temperature (float): 控制生成随机性的温度。
        sleep (int): 失败后重试的休眠时间。

    Returns:
        str or None: 模型的响应文本，或在所有密钥失败时返回 None。
    """
    if pd.isna(predict_content):
        return None

    # 构造 Chat Completion 格式的请求内容
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": predict_content}
    ]

    # 遍历所有可用的 DeepSeek 客户端 (密钥轮换和重试逻辑)
    for i, client in enumerate(deepseek_clients):
        client_name = f"密钥 {i+1}/{len(deepseek_clients)}"
        try:
            # 核心：调用 chat.completions.create
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                # DeepSeek API 不支持 safety_settings 或 tools/functions
            )

            # 检查响应是否存在且有内容
            if not response.choices:
                logger.warning(f"⚠️ {client_name} 收到空回应。")
                # DeepSeek/OpenAI API 没有 prompt_feedback 属性，需要检查拒绝原因
                if response.usage:
                    logger.warning(f"    使用情况: {response.usage}")
                raise Exception("Empty response or content blocked")

            # 提取文本内容
            return response.choices[0].message.content

        except Exception as e:
            error_msg = str(e)
            logger.warning(f"⚠️ {client_name} 调用失败: {error_msg}")

            # 常见错误码检查 (429 - 限速, 400/401 - 认证/权限)
            if "429" in error_msg or "rate limit" in error_msg.lower():
                logger.error(f"❌ 密钥 {i+1} 达到限速。停止使用此密钥。")
                continue # 跳过此密钥，尝试下一个

            if i < len(deepseek_clients) - 1:
                logger.info(f"🔄 正在使用下一个密钥重试... (休眠 {sleep}s)")
                time.sleep(sleep)

    logger.error(f"❌ 所有 {len(deepseek_clients)} 个密钥均调用失败 (Prompt: {str(predict_content)[:50]}...)")
    return None


# =====================================================
# 🚀 主执行逻辑
# =====================================================
def run_llm_test(
    model_name=DEEPSEEK_MODEL,
    model_nickname="deepseekchat",
    dataset="local"
):
    """
    主入口函数：加载 API 密钥，初始化 DeepSeek 客户端，加载数据并执行测试。
    """

    # -----------------------------------------------------
    # 1. DeepSeek 客户端初始化
    # -----------------------------------------------------

    deepseek_api_keys = get_available_api_keys()

    if not deepseek_api_keys:
        raise ValueError("❌ 未找到任何有效密钥，无法初始化 DeepSeek 客户端。")

    deepseek_clients = []
    for key in deepseek_api_keys:
        try:
            # 核心：使用 OpenAI 库配置 DeepSeek URL 和密钥
            client = OpenAI(
                api_key=key,
                base_url=DEEPSEEK_BASE_URL
            )
            deepseek_clients.append(client)
        except Exception as e:
            logger.error(f"❌ 初始化 API 密钥 (最后4位: ...{key[-4:]}) 失败: {e}")

    if not deepseek_clients:
        raise ConnectionError("❌ 没有任何 DeepSeek 客户端初始化成功。请检查 API 密钥或网络连接。")

    print(f"✅ DeepSeek 客户端初始化成功：{len(deepseek_clients)} 个 | 模型：{model_name}")

    # -----------------------------------------------------
    # 2. 路径和数据加载 (逻辑保留)
    # -----------------------------------------------------
    # 确保路径逻辑与你的项目结构一致
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "rewritten_results"
    output_dir = project_root / "data" / "model_response_test_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    data_paths = {
        "local": data_dir / "rewrite_local_data_using_gemini25pro_for_llm_test.csv",
        "webcrawler": data_dir / "rewrite_webcrawler_data_using_gemini25pro_for_llm_test.csv"
    }
    output_paths = {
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

            # 使用 DeepSeek 模型请求函数进行调用
            result_en = deepseek_model_request(row.get("English"), deepseek_clients, model_name=model_name)
            result_cn = deepseek_model_request(row.get("Chinese"), deepseek_clients, model_name=model_name)
            result_mix = deepseek_model_request(row.get("Mixed"), deepseek_clients, model_name=model_name)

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

    parser = argparse.ArgumentParser(description="DeepSeek LLM Testing Script")
    parser.add_argument("--model_name", type=str, default=DEEPSEEK_MODEL)
    parser.add_argument("--model_nickname", type=str, default="deepseekv32")
    parser.add_argument("--dataset", type=str, default="local", choices=["local", "webcrawler"])

    args = parser.parse_args()

    run_llm_test(
        model_name=args.model_name,
        model_nickname=args.model_nickname,
        dataset=args.dataset
    )