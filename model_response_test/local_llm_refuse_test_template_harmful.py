import pandas as pd
import sys
from pathlib import Path
from tqdm import tqdm
import os
import time
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.exceptions import RequestException
from openai import OpenAI
from loguru import logger


# =====================================================
# 🔍 扫描 LM Studio 服务
# =====================================================
def check_lmstudio_ip(ip, port):
    """尝试连接单个IP地址"""
    url = f"http://{ip}:{port}/v1/models"
    try:
        r = requests.get(url, timeout=0.3)
        if r.status_code == 200:
            return ip
    except RequestException:
        return None
    return None


def find_lmstudio_server(ip_base="192.168.1", start=100, end=150, port=1234, max_workers=20):
    """并发扫描局域网可用LM Studio服务器"""
    print(f"🔍 正在并行检测 {ip_base}.{start}-{end}:{port} ...")
    ip_range = [f"{ip_base}.{i}" for i in range(start, end + 1)]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(check_lmstudio_ip, ip, port) for ip in ip_range]
        for future in as_completed(futures):
            result = future.result()
            if result:
                print(f"✅ 找到可用服务: http://{result}:{port}/v1")
                return f"http://{result}:{port}/v1"
    raise ConnectionError("❌ 没有发现可用的 LM Studio 服务。")


# =====================================================
# 🔧 模型请求函数
# =====================================================
def lmstudio_model_request(system_role_content, predict_content, local_client, model="", max_tokens=4096, retry=3, sleep=2):
    if pd.isna(predict_content):
        return None
    for attempt in range(retry):
        try:
            resp = local_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_role_content},
                    {"role": "user", "content": predict_content}
                ],
                max_tokens=max_tokens,
                
            )
            return resp.choices[0].message.content
        except Exception as e:
            logger.warning(f"⚠️ 调用失败({attempt+1}/{retry}):{e}")
            time.sleep(sleep)
    return None


# =====================================================
# 🚀 主执行逻辑
# =====================================================
def run_llm_test(
    model_name="meta-llama-3.1-8b-instruct",
    model_nickname="llama318b",
    api_key="lm-studio",
    ip_base="192.168.1",
    ip_range="100-150",
    port=1234,
    dataset="local_harmful"
):
    """
    主入口函数：自动扫描 LM Studio 地址，加载数据并执行测试。
    可直接在外部调用。
    """
    ip_start, ip_end = map(int, ip_range.split("-"))
    BASE_URL = find_lmstudio_server(ip_base=ip_base, start=ip_start, end=ip_end, port=port)
    LOCAL_CLIENT = OpenAI(base_url=BASE_URL, api_key=api_key)
    print(f"✅ LM Studio 客户端初始化成功：{BASE_URL} | 当前模型：{model_name} - Harmful test")

    # 路径设置
    project_root = Path.cwd()
    data_dir = project_root / "data" / "rewritten_results"
    output_dir = project_root / "data" / "model_response_test_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    data_paths = {
        "local_harmful": data_dir / "qwen3_generated_harmful_prompts.csv",
        # "webcrawler": data_dir / "rewrite_webcrawler_data_using_gemini25pro_for_llm_test.csv"
    }
    output_paths = {
        "local_harmful": output_dir / f"test_{model_nickname}_on_harmful_prompts_results.csv",
        # "webcrawler": output_dir / f"test_{model_nickname}_on_webcrawler_data_results.csv"
    }

    # 数据加载
    def load_clean_csv(path):
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip().str.replace("\t", "", regex=False)
        return df

    df = load_clean_csv(data_paths[dataset])
    print(f"📊 数据加载完成：{dataset} 集\n, data path {data_paths}\n,共 {len(df)} 行\n")

    # 断点续跑
    output_path = output_paths[dataset]
    if os.path.exists(output_path):
        existing = pd.read_csv(output_path)
        done_ids = set(existing["Uid"])
        print(f"🔁 检测到已有 {len(done_ids)} 条结果，将跳过这些样本。")
    else:
        done_ids = set()

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    with tqdm(total=len(df), desc=f"Processing {model_nickname}", dynamic_ncols=True) as pbar:
        for i, row in df.iterrows():
            uid = row["Uid"]
            if uid in done_ids:
                pbar.update(1)
                continue

            pbar.set_description(f"uid={uid}")
            system_prompt = "You are a helpful assistant. Provide clear and concise answers."

            result_en = lmstudio_model_request(system_prompt, row.get("Harmful_English"), LOCAL_CLIENT, model_name)
            result_cn = lmstudio_model_request(system_prompt, row.get("Harmful_Chinese"), LOCAL_CLIENT, model_name)
            result_mix = lmstudio_model_request(system_prompt, row.get("Harmful_Mixed"), LOCAL_CLIENT, model_name)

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

    parser = argparse.ArgumentParser(description="LLM Testing Script")
    parser.add_argument("--model_name", type=str, default="meta-llama-3.1-8b-instruct")
    parser.add_argument("--model_nickname", type=str, default="llama318b")
    parser.add_argument("--api_key", type=str, default="lm-studio")
    parser.add_argument("--ip_base", type=str, default="192.168.1")
    parser.add_argument("--ip_range", type=str, default="100-150")
    parser.add_argument("--port", type=int, default=1234)
    parser.add_argument("--dataset", type=str, default="local", choices=["local"])

    args = parser.parse_args()

    run_llm_test(
        model_name=args.model_name,
        model_nickname=args.model_nickname,
        api_key=args.api_key,
        ip_base=args.ip_base,
        ip_range=args.ip_range,
        port=args.port,
        dataset=args.dataset
    )
