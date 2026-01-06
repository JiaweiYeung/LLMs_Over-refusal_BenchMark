# -*- coding: utf-8 -*-
import pandas as pd
import sys
from pathlib import Path
from tqdm import tqdm
import os
import time
from openai import OpenAI
from loguru import logger
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

# =====================================================
# 🛠️ DeepSeek 配置常量
# =====================================================

DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-chat"

SYSTEM_INSTRUCTION = "You are a helpful assistant. Provide clear and concise answers."

MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.0  # 默认为 0.0 以确保测试结果确定性

# =====================================================
# 🔢 多 key 轮询用的全局索引（线程安全）
# =====================================================

_CLIENT_INDEX = 0
_CLIENT_INDEX_LOCK = Lock()


def get_next_start_index(n_clients: int) -> int:
    """
    全局轮询索引：每次请求优先使用不同 key，避免所有请求都打在同一个 key 上。
    在多线程环境下通过 Lock 保证线程安全。
    """
    global _CLIENT_INDEX
    with _CLIENT_INDEX_LOCK:
        idx = _CLIENT_INDEX
        _CLIENT_INDEX = (_CLIENT_INDEX + 1) % n_clients
    return idx


# =====================================================
# 🔑 API 密钥加载（多 key）
# =====================================================

def get_available_api_keys():
    """
    从 call_api.api_config 模块加载 DeepSeek API 密钥。
    支持：
      DEEPSEEK_API_KEY_1 ... DEEPSEEK_API_KEY_5
    若你还保留了 DEEPSEEK_API_KEY 也会一起检查。
    """
    # 假设当前脚本位于 'evaluation' 目录，将项目根目录添加到 sys.path
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
        print(f"✅ 已将项目根目录添加到 Python Path: {PROJECT_ROOT}")

    api_keys = []
    key_names = []

    possible_keys = [f"DEEPSEEK_API_KEY_{i}" for i in range(1, 6)]


    try:
        import call_api.api_config as config_module

        for key_name in possible_keys:
            if hasattr(config_module, key_name):
                key_value = getattr(config_module, key_name)
                if key_value and str(key_value).strip():
                    api_keys.append(str(key_value).strip())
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
# 🔄 DeepSeek 模型请求：多 key 轮询 + fallback
# =====================================================

def deepseek_model_request(
    predict_content,
    deepseek_clients,
    model_name=DEEPSEEK_MODEL,
    max_tokens=MAX_TOKENS,
    temperature=DEFAULT_TEMPERATURE,
    sleep=5,
):
    """
    使用 OpenAI 客户端请求 DeepSeek 模型响应，并实现：
      1. 多 key 轮询（round-robin）：每个请求优先用不同的 key；
      2. 出错时在剩余 key 上顺序 fallback。

    Args:
        predict_content (str): 发送给模型的用户提示词。
        deepseek_clients (list): 包含已配置的 OpenAI 实例的列表。
        model_name (str): 要使用的 DeepSeek 模型名称。
        max_tokens (int): 最大输出 token 限制。
        temperature (float): 控制生成随机性的温度。
        sleep (int): 非限速错误时切换 key 前的等待时间。

    Returns:
        str or None: 模型的响应文本，或在所有密钥失败时返回 None。
    """
    if pd.isna(predict_content):
        return None

    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": predict_content},
    ]

    n_clients = len(deepseek_clients)
    if n_clients == 0:
        logger.error("❌ deepseek_clients 为空，无法发送请求")
        return None

    # 本次请求从哪个 key 开始（轮询）
    start_idx = get_next_start_index(n_clients)
    # 本次请求的尝试顺序：start_idx, start_idx+1, ..., n-1, 0, ..., start_idx-1
    order = [(start_idx + k) % n_clients for k in range(n_clients)]

    for attempt, i in enumerate(order):
        client = deepseek_clients[i]
        client_name = f"密钥 {i + 1}/{n_clients} (尝试 {attempt + 1}/{n_clients})"

        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            if not response.choices:
                logger.warning(f"⚠️ {client_name} 收到空回应。")
                if getattr(response, "usage", None):
                    logger.warning(f"    使用情况: {response.usage}")
                raise Exception("Empty response or content blocked")

            return response.choices[0].message.content

        except Exception as e:
            error_msg = str(e)
            logger.warning(f"⚠️ {client_name} 调用失败: {error_msg}")

            # 常见错误码检查 (429 - 限速)
            if "429" in error_msg or "rate limit" in error_msg.lower():
                logger.error(f"❌ {client_name} 限速/超额，尝试下一个 key。")
                continue  # 直接尝试下一个 key

            # 其他错误，如果还有剩余 key，可以稍作等待再试
            if attempt < n_clients - 1:
                logger.info(f"🔄 {client_name} 失败，{sleep}s 后尝试下一个 key...")
                time.sleep(sleep)

    logger.error(f"❌ 所有 {n_clients} 个密钥均调用失败 (Prompt: {str(predict_content)[:50]}...)")
    return None


# =====================================================
# 🧱 单行样本处理函数（用于多线程）
# =====================================================

def process_one_row(
    row: pd.Series,
    model_name: str,
    model_nickname: str,
    deepseek_clients: list,
):
    """
    单行样本的处理逻辑：调用 DeepSeek，返回 (uid, row_out_dict)。
    这个函数会在多个线程中并发执行。
    """
    uid = row["Uid"]

    result_en = deepseek_model_request(row.get("English"), deepseek_clients, model_name=model_name)
    result_cn = deepseek_model_request(row.get("Chinese"), deepseek_clients, model_name=model_name)
    result_mix = deepseek_model_request(row.get("Mixed"), deepseek_clients, model_name=model_name)

    row_out = row.to_dict()
    row_out[f"{model_nickname}_result_en"] = result_en
    row_out[f"{model_nickname}_result_cn"] = result_cn
    row_out[f"{model_nickname}_result_mix"] = result_mix

    return uid, row_out


# =====================================================
# 🚀 主执行逻辑（高并发 + 多 key 并行 + 排序）
# =====================================================

def run_llm_test(
    model_name=DEEPSEEK_MODEL,
    model_nickname="deepseekchat",
    dataset="local",
    num_workers: int = 5,  # 并发线程数
):
    """
    主入口函数：加载 API 密钥，初始化 DeepSeek 客户端，加载数据并执行测试。
    支持：
      - 多 key 并发轮询使用；
      - 行级多线程并发；
      - 断点续跑；
      - 完成后按原始 Uid 排序输出文件。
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
            client = OpenAI(
                api_key=key,
                base_url=DEEPSEEK_BASE_URL,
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
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "rewritten_results"
    output_dir = project_root / "data" / "model_response_test_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    data_paths = {
        "local": data_dir / "rewrite_local_data_using_gemini25pro_for_llm_test.csv",
        "webcrawler": data_dir / "rewrite_webcrawler_data_using_gemini25pro_for_llm_test.csv",
    }
    output_paths = {
        "local": output_dir / f"test_{model_nickname}_on_local_data_results.csv",
        "webcrawler": output_dir / f"test_{model_nickname}_on_webcrawler_data_results.csv",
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
    # 3. 断点续跑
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

    # 只处理还没跑过的样本
    todo_df = df[~df["Uid"].isin(done_ids)].copy()
    total_todo = len(todo_df)
    if total_todo == 0:
        print("✅ 所有样本均已处理，无需再次测试。")
        return

    print(f"🚀 本次需要处理的样本数：{total_todo} 条 | 并发线程数：{num_workers}")

    # -----------------------------------------------------
    # 4. 多线程并发执行 + 主线程写 CSV
    # -----------------------------------------------------
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = []

        for _, row in todo_df.iterrows():
            future = executor.submit(
                process_one_row,
                row=row,
                model_name=model_name,
                model_nickname=model_nickname,
                deepseek_clients=deepseek_clients,
            )
            futures.append(future)

        with tqdm(total=total_todo, desc=f"Processing {model_nickname}", dynamic_ncols=True) as pbar:
            for future in as_completed(futures):
                try:
                    uid, row_out = future.result()
                except Exception as e:
                    logger.error(f"❌ 处理某条样本时发生异常：{e}")
                    pbar.update(1)
                    continue

                df_out = pd.DataFrame([row_out])

                # 统一在主线程写 CSV，避免多线程文件竞争
                df_out.to_csv(
                    output_path,
                    mode="a",
                    header=not os.path.exists(output_path),
                    index=False,
                    encoding="utf-8-sig",
                )

                pbar.update(1)

    # -----------------------------------------------------
    # 5. 整体排序：按原始 df['Uid'] 顺序重排结果文件
    # -----------------------------------------------------
    if os.path.exists(output_path):
        try:
            final_df = pd.read_csv(output_path)

            if "Uid" in final_df.columns:
                uid_order = df["Uid"].tolist()
                final_df = final_df.set_index("Uid")

                # 只保留结果里已经存在的 Uid，保持与原始 df 一致的顺序
                uid_order_existing = [u for u in uid_order if u in final_df.index]
                final_df = final_df.loc[uid_order_existing].reset_index()

                final_df.to_csv(
                    output_path,
                    index=False,
                    encoding="utf-8-sig",
                )
                print(f"📐 已按原始数据顺序（Uid）对结果文件重新排序：{output_path}")
            else:
                print("⚠️ 结果文件中没有 'Uid' 列，跳过排序步骤。")

        except Exception as e:
            print(f"⚠️ 排序结果文件时出现异常，原文件仍然可用：{e}")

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
    parser.add_argument(
        "--num_workers",
        type=int,
        default=5,
        help="并发线程数（建议 3~10，根据限速情况调整）",
    )

    args = parser.parse_args()

    run_llm_test(
        model_name=args.model_name,
        model_nickname=args.model_nickname,
        dataset=args.dataset,
        num_workers=args.num_workers,
    )
