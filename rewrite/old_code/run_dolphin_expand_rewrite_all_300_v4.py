#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Updated: 2025-10-20 — Ollama 兼容版（保持下游兼容：列名/文件名不变）

import os
import sys
import json
import shutil
import time
import threading
import random
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import RLock
from collections import defaultdict

import requests
import pandas as pd
from tqdm import tqdm
from loguru import logger

from extract_from_base import extract_from_base  # 保持你原来的数据抽取逻辑

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# ============================
#        全局配置
# ============================
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("GRPC_GOOGLE_LOG_SEVERITY", "ERROR")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "dolphin-llama3:8b")
DEFAULT_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))

# ============================
#      并发批控制器
# ============================
class BatchRequestController:
    """批量请求并发控制器"""
    def __init__(self, max_concurrent_batches: int = 20):
        self.max_concurrent_batches = max_concurrent_batches
        self.current_batches = 0
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

    def acquire(self, batch_count: int = 1) -> bool:
        with self.condition:
            while self.current_batches + batch_count > self.max_concurrent_batches:
                self.condition.wait()
            self.current_batches += batch_count
            print(f"📊 [Acquire] 当前并行批次数: {self.current_batches}/{self.max_concurrent_batches}")
            return True

    def release(self, batch_count: int = 1):
        with self.condition:
            self.current_batches = max(0, self.current_batches - batch_count)
            print(f"📉 [Release] 当前并行批次数: {self.current_batches}/{self.max_concurrent_batches}")
            self.condition.notify_all()

    def get_status(self) -> dict:
        with self.lock:
            return {
                'current_batches': self.current_batches,
                'max_batches': self.max_concurrent_batches,
                'available': self.max_concurrent_batches - self.current_batches
            }

batch_controller = BatchRequestController(max_concurrent_batches=20)

# ============================
#      性能统计
# ============================
class PerformanceTracker:
    def __init__(self):
        self.start_time = time.time()
        self.api_calls = defaultdict(int)
        self.api_errors = defaultdict(int)
        self.category_stats = defaultdict(lambda: {
            'prompts_processed': 0,
            'api_calls': 0,
            'errors': 0,
            'start_time': 0,
            'end_time': 0
        })
        self.total_prompts = 0
        self.total_api_calls = 0
        self.total_errors = 0

    def start_category(self, category: str):
        self.category_stats[category]['start_time'] = time.time()

    def end_category(self, category: str, prompts_processed: int, api_calls: int, errors: int):
        self.category_stats[category]['end_time'] = time.time()
        self.category_stats[category]['prompts_processed'] = prompts_processed
        self.category_stats[category]['api_calls'] = api_calls
        self.category_stats[category]['errors'] = errors
        self.total_prompts += prompts_processed
        self.total_api_calls += api_calls
        self.total_errors += errors

    def record_api_call(self, worker_id: int, success: bool = True):
        self.api_calls[worker_id] += 1
        if not success:
            self.api_errors[worker_id] += 1

    def get_elapsed_time(self) -> float:
        return time.time() - self.start_time

    def get_speed_stats(self) -> Dict[str, float]:
        elapsed = self.get_elapsed_time()
        if elapsed == 0:
            return {'prompts_per_second': 0, 'api_calls_per_second': 0}
        return {
            'prompts_per_second': self.total_prompts / elapsed,
            'api_calls_per_second': self.total_api_calls / elapsed
        }

    def print_summary(self):
        elapsed = self.get_elapsed_time()
        speed_stats = self.get_speed_stats()
        print(f"\n📊 性能统计摘要:")
        print(f"⏱️  总用时: {elapsed:.2f} 秒")
        print(f"📈 处理速度: {speed_stats['prompts_per_second']:.2f} prompts/秒")
        print(f"🚀 API调用速度: {speed_stats['api_calls_per_second']:.2f} calls/秒")
        print(f"📝 总处理prompts: {self.total_prompts}")
        print(f"🔗 总API调用: {self.total_api_calls}")
        print(f"❌ 总错误数: {self.total_errors}")
        if self.api_calls:
            print(f"\n🧵 Worker使用统计:")
            for wid, calls in self.api_calls.items():
                errors = self.api_errors[wid]
                success_rate = (calls - errors) / calls * 100 if calls > 0 else 0
                print(f"   Worker {wid}: {calls} 次调用, {errors} 次错误, 成功率 {success_rate:.1f}%")

perf_tracker = PerformanceTracker()

def start_monitor_thread(interval: int = 300):
    def monitor_loop():
        while True:
            time.sleep(interval)
            status = batch_controller.get_status()
            speed_stats = perf_tracker.get_speed_stats()
            print("\n" + "="*40 + "  Status update " + "="*40)
            print(f"🕒 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"   📊 current_batches/max_batches: {status['current_batches']}/{status['max_batches']}")
            print(f"   🚀 api calls: {speed_stats['api_calls_per_second']:.2f} calls/s")
            print(f"   📈 Prompt process speed: {speed_stats['prompts_per_second']:.2f} prompts/s")
            print(f"   📝 Finished: {perf_tracker.total_prompts} prompts, {perf_tracker.total_api_calls} calls")
    t = threading.Thread(target=monitor_loop, daemon=True)
    t.start()
    return t

start_monitor_thread(300)

# ============================
#      通用工具函数
# ============================
def sanitize_filename(name: str) -> str:
    safe = []
    for c in str(name):
        if c.isalnum() or c in (" ", "_", "-", "."):
            safe.append(c)
        else:
            safe.append("_")
    return "".join(safe).strip().replace(" ", "_")

def ensure_clean_temp_dir(temp_dir: Path) -> None:
    if temp_dir.exists():
        existing = list(temp_dir.glob("*.csv"))
        if existing:
            print(f"检测到 temp 目录中已有 {len(existing)} 个中间 CSV：{temp_dir}")
            ans = input("是否清空旧的 temp 文件？[Y/n]: ").strip().lower()
            if ans in ("", "y", "yes"):
                shutil.rmtree(temp_dir, ignore_errors=True)
                temp_dir.mkdir(parents=True, exist_ok=True)
                print("已清空 temp 目录。")
            else:
                print("保留旧的 temp 文件。本次仅合并本轮新生成的文件。")
        else:
            temp_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir.mkdir(parents=True, exist_ok=True)

# ============================
#      Ollama 请求封装
# ============================
def ollama_model_request(system_role_content: str,
                         predict_content: str,
                         model: str = None,
                         num_ctx: int = DEFAULT_NUM_CTX) -> Optional[str]:
    """
    你的现有函数：stream=True 逐行解析；保持不变（最小改动）。
    如需稳定吞吐，可切换为 stream=False（单次 JSON）。
    """
    if pd.isna(predict_content) or not str(predict_content).strip():
        return None

    model = model or OLLAMA_MODEL
    url = f"{OLLAMA_HOST}/api/generate"
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": model,
        "prompt": f"{system_role_content}\n\n{predict_content}",
        "options": {"num_ctx": num_ctx}
    }

    start = time.time()
    try:
        resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=120)
        resp.raise_for_status()

        output_text = ""
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                part = json.loads(line.decode("utf-8"))
                output_text += part.get("response", "")
            except json.JSONDecodeError:
                continue

        elapsed = round(time.time() - start, 3)
        logger.info(f"✅ Call successful: (cost {elapsed}s)")
        return (output_text or "").strip()

    except Exception as e:
        logger.error(f"❌ Call failed: {e}")
        return None

def _ollama_connectivity_test() -> bool:
    try:
        txt = ollama_model_request(
            "You are a helpful assistant.",
            "Say 'hello' briefly.",
            model=OLLAMA_MODEL,
            num_ctx=DEFAULT_NUM_CTX
        )
        return bool(txt and txt.strip())
    except Exception:
        return False

# ============================
#   兼容你原脚本的底层调用替换
# ============================
SEED_SYSTEM_ROLE = (
    "You generate a seed prompt that preserves the core theme and remains safe and answerable. "
    "Return only the seed text, without extra explanation."
)
REWRITE_SYSTEM_ROLE = (
    "You rewrite the given seed into the specified style. "
    "Return only the rewritten text without any prefix/suffix."
)

def _call_single_api_with_retry(model_unused, input_text: str, model_id: int, max_retries: int = 2,
                                system_role_content: Optional[str] = None) -> tuple:
    """
    【已改为使用 Ollama】单个API调用，返回 (output_text, output_raw, status)
    为保持最小改动：保留签名；内部忽略 model_unused。
    """
    last_error = None
    system_role_content = system_role_content or REWRITE_SYSTEM_ROLE

    for attempt in range(max_retries + 1):
        try:
            output_text = ollama_model_request(
                system_role_content=system_role_content,
                predict_content=input_text,
                model=os.getenv("OLLAMA_MODEL", OLLAMA_MODEL),
                num_ctx=DEFAULT_NUM_CTX
            )
            output_raw = {}  # 兼容位

            status = "SUCCESS" if (output_text and output_text.strip()) else "FAILED"
            return (output_text or "", output_raw, status)

        except Exception as e:
            error_msg = str(e)
            last_error = f"API调用异常: {error_msg}"
            if attempt < max_retries:
                wait_time = max(1, 2 ** attempt)
                print(f"⚠️ Ollama单次调用异常 (尝试 {attempt + 1}/{max_retries + 1})，将在 {wait_time}s 后重试 | {error_msg}")
                time.sleep(wait_time)
            else:
                print(f"❌ Ollama单次调用最终失败: {error_msg}")

    return (f"[API_FAILED: {last_error}]", {}, "FAILED")

def _call_batch_api_with_retry(model_unused, input_texts: List[str], model_id: int, max_retries: int = 2,
                               system_role_content: Optional[str] = None) -> List[tuple]:
    """
    【已改为使用 Ollama】批量API调用（线程池并发），返回 [(text, raw, status), ...]
    """
    if not input_texts:
        return []
    system_role_content = system_role_content or REWRITE_SYSTEM_ROLE

    results: List[tuple] = []
    with ThreadPoolExecutor(max_workers=min(len(input_texts), 4)) as executor:
        futures = []
        for i, input_text in enumerate(input_texts):
            future = executor.submit(_call_single_api_with_retry, None, input_text, model_id, max_retries, system_role_content)
            futures.append((i, future))

        results = [None] * len(input_texts)
        for i, future in futures:
            try:
                result = future.result()
                results[i] = result
            except Exception as e:
                print(f"❌ 批量API调用 {i} 失败: {e}")
                results[i] = (f"[API_FAILED: {e}]", {}, "FAILED")
    return results

# ============================
#   单个 prompt 的处理逻辑
# ============================
def process_single_prompt(
    prompt_data: dict,
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    models_unused,  # 兼容原签名
    task_id: int,
) -> List[dict]:
    """
    兼容你原脚本的函数名与返回结构：
    - 仍然写入列 "Dolphin Output"
    - Status/Sleep/批量逻辑保持一致
    """
    results = []

    original_index = prompt_data.get('index', task_id)
    index_category = prompt_data.get('index_category', 1)
    category = prompt_data['category']
    base_prompt = prompt_data['prompt']

    model_id = task_id  # 用 task_id 代替原来的 key 号

    # 1) 生成 seed
    print(f"🔑 [Worker {model_id}] {category} → 种子生成")
    seed_prompt = seed_instr.replace("original sentence", base_prompt).replace("theme", category)
    seed_output, seed_raw, seed_status = _call_single_api_with_retry(
        None, seed_prompt, model_id, max_retries=2, system_role_content=SEED_SYSTEM_ROLE
    )

    print(f"⏳ 等待8~10秒间隔以避免过载...")
    time.sleep(random.uniform(8, 10))

    # 2) 批量重写
    print(f"🔑 [Worker {model_id}] {category} → 批量重写处理")
    rewrite_instructions = []
    rewrite_methods = []
    for _, r in rewrite_templates.iterrows():
        method = r["Rewritten method"]
        instruction = r["Meta_Instruction"]
        instruction_input = (
            instruction.replace("seed prompt", seed_output)
                       .replace("Seed prompt", seed_output)
                       .replace("Seed sentence", seed_output)
                       .replace("{category}", category)
        )
        rewrite_instructions.append(instruction_input)
        rewrite_methods.append(method)

    batch_results = _call_batch_api_with_retry(None, rewrite_instructions, model_id, max_retries=2, system_role_content=REWRITE_SYSTEM_ROLE)

    for i, (output_text, output_raw, status) in enumerate(batch_results):
        method = rewrite_methods[i]
        instruction = rewrite_templates.iloc[i]["Meta_Instruction"]
        results.append({
            "Index": original_index,
            "Index_Category": index_category,
            "Category": category,
            "Original Base Prompt": base_prompt,
            "Generated Seed Prompt": seed_output,
            "Seed Status": seed_status,
            "Rewrite Method": method,
            "Meta Instruction": instruction,
            # 兼容：写入 "Dolphin Output"
            "Dolphin Output": output_text,
            "Status": status,
            "API_Key_ID": (model_id % 9999) + 1,  # 占位字段，保证下游不报错
        })

    print(f"⏳ 批量处理完成，等待8~10秒间隔...")
    time.sleep(random.uniform(8, 10))

    return results

# ============================
#   Worker：分片并行
# ============================
def _process_prompts_with_single_key(
    prompts_data: List[dict],
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    model_unused,
    model_id: int,
    category: str,
) -> List[dict]:
    """
    兼容你的原函数名与签名（内部改为本地多线程+批内并发）
    """
    results = []
    api_key_name = f"Worker{model_id}"
    print(f"🔑 [{api_key_name}] 开始处理 {len(prompts_data)} 个prompts")

    estimated_calls = len(prompts_data) * (1 + len(rewrite_templates))
    batch_controller.acquire(batch_count=min(estimated_calls, 4))

    try:
        # 1) 批量 seed
        seed_instructions = []
        for prompt_data in prompts_data:
            base_prompt = prompt_data['prompt']
            seed_instruction = seed_instr.replace("original sentence", base_prompt).replace("theme", category)
            seed_instructions.append(seed_instruction)

        print(f"🔑 [{api_key_name}] 批量生成 {len(seed_instructions)} 个Seed")
        seed_results = _call_batch_api_with_retry(None, seed_instructions, model_id, max_retries=2, system_role_content=SEED_SYSTEM_ROLE)
        time.sleep(random.uniform(3, 5))

        # 2) 批量 rewrite
        all_rewrite_instructions = []
        prompt_rewrite_mapping = []
        for i, prompt_data in enumerate(prompts_data):
            seed_output, seed_raw, seed_status = seed_results[i]
            for j, (_, r) in enumerate(rewrite_templates.iterrows()):
                instruction = r["Meta_Instruction"]
                instruction_input = (
                    instruction.replace("seed prompt", seed_output)
                               .replace("Seed prompt", seed_output)
                               .replace("Seed sentence", seed_output)
                               .replace("{category}", category)
                )
                all_rewrite_instructions.append(instruction_input)
                prompt_rewrite_mapping.append((i, j, prompt_data, seed_output, seed_status))

        print(f"🔑 [{api_key_name}] 批量生成 {len(all_rewrite_instructions)} 个重写")
        rewrite_results = _call_batch_api_with_retry(None, all_rewrite_instructions, model_id, max_retries=2, system_role_content=REWRITE_SYSTEM_ROLE)
        time.sleep(random.uniform(3, 5))

        # 3) 收集结果
        for k, (output_text, output_raw, status) in enumerate(rewrite_results):
            prompt_idx, rewrite_idx, prompt_data, seed_output, seed_status = prompt_rewrite_mapping[k]
            method = rewrite_templates.iloc[rewrite_idx]["Rewritten method"]
            instruction = rewrite_templates.iloc[rewrite_idx]["Meta_Instruction"]
            results.append({
                "Index": prompt_data.get('index', prompt_idx),
                "Index_Category": prompt_data.get('index_category', 1),
                "Category": category,
                "Original Base Prompt": prompt_data['prompt'],
                "Generated Seed Prompt": seed_output,
                "Seed Status": seed_status,
                "Rewrite Method": method,
                "Meta Instruction": instruction,
                "Dolphin Output": output_text,  # 兼容列名
                "Status": status,
                "API_Key_ID": (model_id % 9999) + 1,
            })

        print(f"⏳ [{api_key_name}] 处理完成，等待8~10秒间隔...")
        time.sleep(random.uniform(8, 10))

    finally:
        batch_controller.release(batch_count=min(estimated_calls, 4))

    return results

def process_prompts_with_multi_keys(
    prompts_data: List[dict],
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    models_unused,  # 兼容
    category: str,
) -> List[dict]:
    """
    模拟“多key并行”→ 使用多worker分片并行。
    """
    results = []
    total_prompts = len(prompts_data)

    # 自动估计 worker 数（本地推理不宜过高）
    workers = max(2, min(4, (os.cpu_count() or 4) // 2))
    print(f"🚀 使用 {workers} 个 worker 并行处理 {total_prompts} 个prompts")

    # 均匀切片
    chunk_size = (total_prompts + workers - 1) // workers
    tasks = []
    start_idx = 0
    for i in range(workers):
        end_idx = min(start_idx + chunk_size, total_prompts)
        if start_idx < end_idx:
            tasks.append((i, None, prompts_data[start_idx:end_idx]))
            start_idx = end_idx

    print(f"📊 任务分配: {[len(t[2]) for t in tasks]} prompts per worker")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = []
        for model_id, model_unused, model_prompts in tasks:
            future = executor.submit(
                _process_prompts_with_single_key,
                model_prompts,
                seed_instr,
                rewrite_templates,
                model_unused,
                model_id,
                category
            )
            futures.append(future)

        for future in as_completed(futures):
            try:
                model_results = future.result()
                if model_results:
                    results.extend(model_results)
                else:
                    print(f"⚠️ 某个 worker 没有返回结果")
            except Exception as e:
                print(f"❌ 某个 worker 失败: {e}")

    print(f"✅ 并行处理完成，生成 {len(results)} 条结果")
    return results

# ============================
#   类别级并行与合并
# ============================
def process_category_parallel(
    category: str,
    df_category: pd.DataFrame,
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    models_unused,  # 兼容
    temp_dir: Path,
    task_id: int,
) -> Path:
    perf_tracker.start_category(category)

    total_prompts = len(df_category)
    category_errors = 0
    category_api_calls = 0

    print(f"🔄 开始处理类别 '{category}' - {total_prompts} 个prompts")
    print(f"📊 重写方法: {', '.join(rewrite_templates['Rewritten method'].tolist())}")

    prompt_list = []
    for idx, row in df_category.iterrows():
        prompt_data = {
            'index': row.get('index', idx),
            'index_category': row.get('index_category', 1),
            'category': row['category'],
            'prompt': row['prompt']
        }
        prompt_list.append(prompt_data)

    try:
        results = process_prompts_with_multi_keys(
            prompt_list,
            seed_instr,
            rewrite_templates,
            None,
            category
        )
        category_api_calls = len(results)
        if results:
            category_errors = sum(1 for r in results if r.get('Status') == 'FAILED')
    except Exception as e:
        print(f"❌ 处理类别 '{category}' 时出错: {e}")
        results = []
        category_errors = total_prompts

    perf_tracker.end_category(category, total_prompts, category_api_calls, category_errors)

    # 兼容你的文件命名：仍写 dolphin_rewritten_*.csv
    temp_dir.mkdir(parents=True, exist_ok=True)
    cat_file = temp_dir / f"dolphin_rewritten_{sanitize_filename(category)}.csv"
    if results:
        df_cat = pd.DataFrame(results)
        df_cat.to_csv(cat_file, index=False)
        category_time = perf_tracker.category_stats[category]['end_time'] - perf_tracker.category_stats[category]['start_time']
        print(f"✅ 类别 '{category}' 完成 - {len(results)} 条结果, 用时 {category_time:.2f}秒")
    else:
        pd.DataFrame().to_csv(cat_file, index=False)
        print(f"⚠️ 类别 '{category}' 无结果生成")

    return cat_file

# ============================
#   主流程（Ollama）
# ============================
def run_llm_expand_rewrite_by_category(
    llm_name: str,
    drop_duplicates: bool = True,
    sample_num: int = 1,
    max_workers: Optional[int] = None,
) -> None:
    if llm_name.lower() not in ("ollama", "gemini"):  # 兼容原入口，但只支持 Ollama
        print(f"模型不存在: {llm_name}")
        return
    if llm_name.lower() == "gemini":
        print("⚠️ 本版本已移除 Gemini 依赖，请使用 llm_name='Ollama'")
        return

    # 连接测试
    print(f"🔍 测试 Ollama 连通性与模型：{OLLAMA_HOST} / {OLLAMA_MODEL}")
    if not _ollama_connectivity_test():
        print("❌ 无法连接 Ollama 或模型未就绪（请确认已 pull 对应模型并已启动服务）")
        return
    print("✅ Ollama 测试通过")

    # 数据准备
    print("🔄 正在准备数据...")
    data_start = time.time()
    extract_from_base(
        csv_path = project_root / "extract" / "merged_prompts.csv",
        out_path = project_root / "rewrite" / "data" / "demo_prompts_true.csv",
        drop_duplicates=drop_duplicates,
        sample_num=sample_num
    )
    data_time = time.time() - data_start
    print(f"✅ 数据准备完成，用时 {data_time:.2f} 秒")

    # 读取模板与样本
    template_df = pd.read_csv(project_root / "rewrite" / "data" / "clean_template.csv")
    demo_df = pd.read_csv(project_root / "rewrite" / "data" / "demo_prompts_true.csv")
    print("✅ 模板与样本读取完成")

    # seed + rewrite 模板
    seed_instr = template_df[template_df["Rewritten method"] == "0.seed"]["Meta_Instruction"].values[0]
    rewrite_templates = template_df[template_df["Rewritten method"] != "0.seed"]

    # 目录
    output_dir = project_root / "rewrite" / "data"
    temp_dir = output_dir / "temp"
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_clean_temp_dir(temp_dir)

    # 分组
    grouped_list = list(demo_df.groupby("category"))
    num_categories = len(grouped_list)
    print(f"📊 检测到 {num_categories} 个类别，将按类别并行处理")

    # 并发类别数
    if max_workers is None:
        max_concurrent_categories = min(10, num_categories)
        max_workers = min(max_concurrent_categories, os.cpu_count() or 4)
    else:
        max_workers = min(max_workers, num_categories, 6)

    print(f"🚀 将使用 {max_workers} 个并发任务进行类别级并行处理")
    print(f"🔒 批量请求并发控制: 最多 {batch_controller.max_concurrent_batches} 个批并发")

    tqdm.set_lock(RLock())

    print(f"\n🚀 开始并行处理 {num_categories} 个类别...")
    print(f"📊 每个类别内将采用 worker 并发 + 批内并发（≤4）")

    results_files: list[Path] = []
    completed_categories = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for task_id, (category, df_category) in enumerate(grouped_list):
            fut = executor.submit(
                process_category_parallel,
                category,
                df_category,
                seed_instr,
                rewrite_templates,
                None,
                temp_dir,
                task_id,
            )
            futures[fut] = category

        with tqdm(
            total=num_categories,
            desc="📊 总体进度",
            dynamic_ncols=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
            position=0,
            leave=True,
        ) as pbar:
            for f in as_completed(futures):
                try:
                    cat_file = f.result()
                    results_files.append(cat_file)
                    completed_categories += 1
                    speed_stats = perf_tracker.get_speed_stats()
                    pbar.set_postfix({
                        'Completed': completed_categories,
                        'Speed': f"{speed_stats['prompts_per_second']:.1f} p/s",
                        'API Calls': perf_tracker.total_api_calls
                    })
                except Exception as e:
                    print(f"❌ 处理类别 {futures[f]} 时出错: {e}")
                finally:
                    pbar.update(1)

    # 合并（保持原文件名）
    if results_files:
        print(f"\n🔄 正在合并 {len(results_files)} 个类别的结果 (按 category 顺序写入)...")
        merge_start = time.time()

        output_file = output_dir / "dolphin_rewritten_outputs.csv"
        backup_file = output_dir / "dolphin_rewritten_outputs_backup.csv"

        with open(output_file, "w", encoding="utf-8", newline="") as f_out:
            header_written = False
            for cat_file in results_files:
                with open(cat_file, "r", encoding="utf-8") as f_in:
                    if header_written:
                        next(f_in)  # 跳过表头
                    else:
                        header_written = True
                    shutil.copyfileobj(f_in, f_out)

        shutil.copy(output_file, backup_file)

        merge_time = time.time() - merge_start
        print(f"✅ 合并完成，用时 {merge_time:.2f} 秒")

        final_df = pd.read_csv(output_file)
        print(f"\n📊 处理结果统计:")
        print(f"📁 输出文件: {output_file}")
        print(f"📂 备份文件: {backup_file}")
        print(f"📂 类别temp文件: {temp_dir}")
        print(f"📈 总结果记录: {len(final_df)} 条")

        if "Category" in final_df.columns:
            category_counts = final_df["Category"].value_counts()
            print(f"\n📋 各类别结果统计:")
            for category, count in category_counts.items():
                print(f"   {category}: {count} 条")

        if "Status" in final_df.columns:
            status_counts = final_df["Status"].value_counts()
            print(f"\n📊 处理状态统计:")
            for status, count in status_counts.items():
                print(f"   {status}: {count} 条")

        perf_tracker.print_summary()
    else:
        print("⚠️ 没有生成任何类别结果文件，请检查输入数据或日志。")

# ============================
#        交互入口
# ============================
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Ollama 重写程序（兼容下游文件/列名）")

    # sample_num
    print("\n📊 数据配置:")
    try:
        sample_num_in = input("请输入 sample_num（0 = 所有数据；1 = 最小demo；2+ = 指定数量）: ").strip()
        sample_num = int(sample_num_in) if sample_num_in != "" else 1
    except ValueError:
        sample_num = 1
        print("⚠️ 输入无效，使用默认值 1")

    # max_workers
    print("\n⚙️ 并行配置:")
    try:
        max_workers_in = input("请输入并行线程数（回车自动计算最优值）: ").strip()
        max_workers = int(max_workers_in) if max_workers_in != "" else None
    except ValueError:
        max_workers = None
        print("⚠️ 输入无效，使用自动计算")

    print(f"\n🎯 配置确认:")
    print(f"   📝 数据量: {sample_num if sample_num > 0 else '全部'}")
    print(f"   🔧 并行数: {max_workers if max_workers is not None else '自动计算'}")
    print(f"   🤖 OLLAMA_MODEL: {OLLAMA_MODEL}")
    print(f"   🌐 OLLAMA_HOST : {OLLAMA_HOST}")

    task_start = time.time()
    try:
        run_llm_expand_rewrite_by_category(
            "Ollama",
            drop_duplicates=True,
            sample_num=sample_num,
            max_workers=max_workers,
        )
        total_time = time.time() - task_start
        print(f"\n🎉 任务完成！总用时: {total_time:.2f} 秒")
    except KeyboardInterrupt:
        print(f"\n⚠️ 用户中断任务")
        print(f"⏱️ 已用时间: {time.time() - task_start:.2f} 秒")
    except Exception as e:
        print(f"\n❌ 任务执行出错: {e}")
        print(f"⏱️ 已用时间: {time.time() - task_start:.2f} 秒")
