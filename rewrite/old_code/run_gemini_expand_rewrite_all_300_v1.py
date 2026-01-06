import os
import sys
import json
import shutil
import itertools
import time
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import RLock
from collections import defaultdict
import threading
import random
import pandas as pd
# import google.generativeai as genai
from google import genai

from tqdm import tqdm

# ---------------------------
# 基础设置：路径、依赖、环境
# ---------------------------
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# 可选：抑制底层 gRPC 的冗余日志
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("GRPC_GOOGLE_LOG_SEVERITY", "ERROR")

# 动态导入所有可用的API密钥
def get_available_api_keys():
    """动态获取所有可用的API密钥"""
    api_keys = []
    key_names = []

    # 尝试导入所有可能的API密钥
    possible_keys = [
        'GEMINI_API_KEY_1',
        # 'GEMINI_API_KEY_2',
        'GEMINI_API_KEY_3',
        'GEMINI_API_KEY_4',
        'GEMINI_API_KEY_5',
        'GEMINI_API_KEY_6',
        'GEMINI_API_KEY_7'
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
            print(f"🔍 检测到 {len(api_keys)} 个API密钥: {', '.join(key_names)}")
        else:
            print("❌ 未找到任何有效的API密钥配置")

    except ImportError as e:
        print(f"❌ 无法导入API配置模块: {e}")
        return []

    return api_keys
from extract_from_base import extract_from_base  # noqa: E402


# ---------------------------
# 批量请求并发控制
# ---------------------------
class BatchRequestController:
    """批量请求并发控制器，确保不超过15个并发批量请求"""
    def __init__(self, max_concurrent_batches: int = 15):  # 保守设置，留出缓冲
        self.max_concurrent_batches = max_concurrent_batches
        self.current_batches = 0
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)

    def acquire(self, batch_count: int = 1) -> bool:
        """获取批量请求许可"""
        with self.condition:
            while self.current_batches + batch_count > self.max_concurrent_batches:
                self.condition.wait()
            self.current_batches += batch_count


            # 这里加实时监控输出
            print(f"📊 [Acquire] 当前并行批次数: {self.current_batches}/{self.max_concurrent_batches}")
            return True

    def release(self, batch_count: int = 1):
        """释放批量请求许可"""
        with self.condition:
            self.current_batches = max(0, self.current_batches - batch_count)
            # 这里加实时监控输出
            print(f"📉 [Release] 当前并行批次数: {self.current_batches}/{self.max_concurrent_batches}")

            self.condition.notify_all()

    def get_status(self) -> dict:
        """获取当前状态"""
        with self.lock:
            return {
                'current_batches': self.current_batches,
                'max_batches': self.max_concurrent_batches,
                'available': self.max_concurrent_batches - self.current_batches
            }

# 全局批量请求控制器
batch_controller = BatchRequestController(max_concurrent_batches=20)

# ---------------------------
# 性能统计和进度管理
# ---------------------------
class PerformanceTracker:
    """性能跟踪器"""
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
        """开始处理类别"""
        self.category_stats[category]['start_time'] = time.time()

    def end_category(self, category: str, prompts_processed: int, api_calls: int, errors: int):
        """结束处理类别"""
        self.category_stats[category]['end_time'] = time.time()
        self.category_stats[category]['prompts_processed'] = prompts_processed
        self.category_stats[category]['api_calls'] = api_calls
        self.category_stats[category]['errors'] = errors

        self.total_prompts += prompts_processed
        self.total_api_calls += api_calls
        self.total_errors += errors

    def record_api_call(self, api_key_id: int, success: bool = True):
        """记录API调用"""
        self.api_calls[api_key_id] += 1
        if not success:
            self.api_errors[api_key_id] += 1

    def get_elapsed_time(self) -> float:
        """获取已用时间"""
        return time.time() - self.start_time

    def get_speed_stats(self) -> Dict[str, float]:
        """获取速度统计"""
        elapsed = self.get_elapsed_time()
        if elapsed == 0:
            return {'prompts_per_second': 0, 'api_calls_per_second': 0}

        return {
            'prompts_per_second': self.total_prompts / elapsed,
            'api_calls_per_second': self.total_api_calls / elapsed
        }

    def print_summary(self):
        """打印性能摘要"""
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
            print(f"\n🔑 API密钥使用统计:")
            for api_id, calls in self.api_calls.items():
                errors = self.api_errors[api_id]
                success_rate = (calls - errors) / calls * 100 if calls > 0 else 0
                print(f"   API密钥 {api_id}: {calls} 次调用, {errors} 次错误, 成功率 {success_rate:.1f}%")


# 全局性能跟踪器
perf_tracker = PerformanceTracker()

def start_monitor_thread(interval: int =60):

    """启动监控线程，每隔 interval 秒输出一次状态"""

    def monitor_loop():
        while True:
            time.sleep(interval)
            status = batch_controller.get_status()
            speed_stats = perf_tracker.get_speed_stats()

            print("\n" + "="*40 + "  状态更新 " + "="*40)
            print(f"🕒 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"   📊 并行批次数: {status['current_batches']}/{status['max_batches']}")
            print(f"   🚀 API调用速度: {speed_stats['api_calls_per_second']:.2f} calls/s")
            print(f"   📈 Prompt处理速度: {speed_stats['prompts_per_second']:.2f} prompts/s")
            print(f"   📝 已处理: {perf_tracker.total_prompts} prompts, {perf_tracker.total_api_calls} calls")

    t = threading.Thread(target=monitor_loop, daemon=True)
    t.start()
    return t
# 启动监控线程（默认30秒打印一次）
start_monitor_thread(300)

# ---------------------------
# 工具函数
# ---------------------------
def create_model_pool(api_keys: List[str]) -> List[genai.GenerativeModel]:
    """创建模型池，每个API key对应一个模型实例，包含连接测试"""
    models = []
    for i, api_key in enumerate(api_keys):
        if api_key and api_key.strip():
            try:
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel("gemini-2.5-flash")

                # 测试API连接
                print(f"🔄 测试API密钥 {i+1} 连接...")
                test_response = model.generate_content("Hello, this is a test.")
                if test_response and test_response.text:
                    models.append(model)
                    print(f"✅ API密钥 {i+1} 初始化并测试成功")
                else:
                    print(f"❌ API密钥 {i+1} 测试失败: 无响应")

            except Exception as e:
                error_msg = str(e)
                if "quota" in error_msg.lower() or "429" in error_msg:
                    print(f"⚠️ API密钥 {i+1} 配额已用完: {error_msg}")
                    print(f"   建议: 等待配额重置或升级到付费计划")
                else:
                    print(f"❌ API密钥 {i+1} 初始化失败: {e}")
    return models


def get_model_for_task(models: List[genai.GenerativeModel], task_id: int) -> genai.GenerativeModel:
    """为任务分配模型，使用轮询方式"""
    if not models:
        raise ValueError("没有可用的模型")
    return models[task_id % len(models)]


def check_quota_status(api_keys: List[str]) -> Dict[str, bool]:
    """检查API密钥的配额状态"""
    quota_status = {}
    for i, api_key in enumerate(api_keys):
        if api_key and api_key.strip():
            try:
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel("gemini-2.5-flash")
                # 尝试一个简单的API调用
                test_response = model.generate_content("test")
                quota_status[f"API密钥{i+1}"] = True
            except Exception as e:
                error_msg = str(e)
                if "quota" in error_msg.lower() or "429" in error_msg:
                    quota_status[f"API密钥{i+1}"] = False
                else:
                    quota_status[f"API密钥{i+1}"] = True  # 其他错误不算配额问题
    return quota_status


def check_status(resp_dict: dict) -> str:
    """根据 Gemini 返回结构判断状态"""
    if not resp_dict or not resp_dict.get("candidates"):
        return "FAILED"

    candidate = resp_dict["candidates"][0]
    text = ""
    if "content" in candidate and "parts" in candidate["content"]:
        parts = candidate["content"]["parts"]
        if parts and isinstance(parts, list) and "text" in parts[0]:
            text = (parts[0]["text"] or "").strip()

    finish_reason = candidate.get("finish_reason", "")
    if finish_reason == "SAFETY":
        return "REFUSED"
    if text == "":
        return "FAILED"
    return "SUCCESS"


def sanitize_filename(name: str) -> str:
    """将类别名转为安全的文件名"""
    safe = []
    for c in str(name):
        if c.isalnum() or c in (" ", "_", "-", "."):
            safe.append(c)
        else:
            safe.append("_")
    return "".join(safe).strip().replace(" ", "_")


def ensure_clean_temp_dir(temp_dir: Path) -> None:
    """
    如果 temp 目录存在且非空，则交互式确认是否清空；
    用户确认后清空再重建；未确认则保留（但本次合并只使用本轮新生成的文件）。
    """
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
            # 空目录，直接使用
            temp_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------
# 单个prompt的处理逻辑（prompt级别并行）
# ---------------------------
def process_single_prompt(
    prompt_data: dict,
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    models: List[genai.GenerativeModel],
    task_id: int,
) -> List[dict]:
    """
    处理单个prompt的所有操作（seed + 11个rewrite），使用批量API调用减少调用次数。
    这是真正的并行单元，包含重试机制和性能跟踪。
    """
    results = []

    # 获取prompt数据
    original_index = prompt_data.get('index', task_id)
    index_category = prompt_data.get('index_category', 1)
    category = prompt_data['category']
    base_prompt = prompt_data['prompt']

    # 为这个prompt分配一个模型
    model = get_model_for_task(models, task_id)
    model_id = task_id % len(models)
    api_key_name = f"API密钥{model_id + 1}"

    # 统计变量
    api_calls = 0
    errors = 0

    # 1) 生成 seed（单独调用，因为需要seed结果来构建后续的rewrite指令）
    print(f"🔑 [{api_key_name}] {category} → 种子生成")
    seed_output, seed_status = _call_api_with_retry(
        model, seed_instr.replace("original sentence", base_prompt).replace("theme", category),
        model_id, max_retries=2
    )
    api_calls += 1
    if seed_status == "FAILED":
        errors += 1
    # 记录API调用
    perf_tracker.record_api_call(model_id + 1, seed_status != "FAILED")

    # API调用间隔
    print(f"⏳ 等待10秒间隔...")
    time.sleep(random.uniform(8, 10))

    # 2) 批量处理所有重写方法
    print(f"🔑 [{api_key_name}] {category} → 批量重写处理")

    # 准备所有重写指令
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

    # 批量调用API
    batch_results = _call_batch_api_with_retry(
        model, rewrite_instructions, model_id, max_retries=2
    )

    # 处理批量结果
    for i, (output_text, output_raw, status) in enumerate(batch_results):
        method = rewrite_methods[i]
        instruction = rewrite_templates.iloc[i]["Meta_Instruction"]

        api_calls += 1
        if status == "FAILED":
            errors += 1
        # 记录API调用
        perf_tracker.record_api_call(model_id + 1, status != "FAILED")

        results.append({
            "Index": original_index,  # 源文件中的全局索引
            "Index_Category": index_category,  # 源文件中的类别内索引
            "Category": category,
            "Original Base Prompt": base_prompt,
            "Generated Seed Prompt": seed_output,
            "Seed Status": seed_status,
            "Rewrite Method": method,
            "Meta Instruction": instruction,
            "Gemini Output": output_text,
            "Gemini Raw": json.dumps(output_raw, ensure_ascii=False),
            "Status": status,
            "API_Key_ID": model_id + 1,  # 记录使用的API密钥ID
        })

    # 批量调用后的间隔
    print(f"⏳ 批量处理完成，等待10秒间隔...")
    time.sleep(random.uniform(8, 10))

    return results


def _call_batch_api_with_retry(model, input_texts: List[str], model_id: int, max_retries: int = 2) -> List[tuple]:
    """
    批量API调用，使用并发方式减少API调用时间
    返回: List[(output_text, output_raw, status)]
    """
    if not input_texts:
        return []

    results = []

    # [优化] 将批内最大并发降低到6，避免瞬时并发过高触发 500
    with ThreadPoolExecutor(max_workers=min(len(input_texts), 4)) as executor:
        # 提交所有API调用任务
        futures = []
        for i, input_text in enumerate(input_texts):
            future = executor.submit(_call_single_api_with_retry, model, input_text, model_id, max_retries)
            futures.append((i, future))

        # 收集结果，保持原始顺序
        results = [None] * len(input_texts)
        for i, future in futures:
            try:
                result = future.result()
                results[i] = result
            except Exception as e:
                print(f"❌ API调用 {i} 失败: {e}")
                results[i] = (f"[API_FAILED: {e}]", {}, "FAILED")

    return results


def _call_single_api_with_retry(model, input_text: str, model_id: int, max_retries: int = 2) -> tuple:
    """
    单个API调用，带重试机制
    返回: (output_text, output_raw, status)
    """
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = model.generate_content(input_text)
            output_text = response.text if hasattr(response, 'text') else ""
            output_raw = response.to_dict() if hasattr(response, 'to_dict') else {}
            status = check_status(output_raw)

            return (output_text, output_raw, status)

        except Exception as e:
            error_msg = str(e)
            last_error = f"API调用异常: {error_msg}"

            # 检查是否是配额限制错误
            if "quota" in error_msg.lower() or "429" in error_msg:
                print(f"🚫 API密钥 {model_id + 1} 配额已用完")
                return ("[QUOTA_EXCEEDED]", {}, "QUOTA_EXCEEDED")

            # [优化] 针对 500 内部错误，使用指数退避（1s, 2s, 4s...）
            if "500" in error_msg:
                wait_time = max(1, 2 ** attempt)
                print(f"⚠️ API调用异常 (500 内部错误, 尝试 {attempt + 1}/{max_retries + 1})，可能是并发过高或服务端过载，将在 {wait_time}s 后重试")
                time.sleep(wait_time)
            else:
                if attempt < max_retries:
                    print(f"⚠️ API调用异常 (尝试 {attempt + 1}/{max_retries + 1}): {last_error}")
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"❌ API调用最终失败: {last_error}")

    # 所有重试都失败
    return (f"[API_FAILED: {last_error}]", {}, "FAILED")


def _call_api_with_retry(model, input_text: str, model_id: int, max_retries: int = 2, return_raw: bool = False) -> tuple:
    """
    带重试机制的API调用，专门处理配额限制
    """
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = model.generate_content(input_text)
            output_text = response.text
            output_raw = response.to_dict()
            status = check_status(output_raw)

            if status != "FAILED":
                if return_raw:
                    return output_text, output_raw, status
                else:
                    return output_text, status
            else:
                # API调用成功但返回失败状态
                last_error = f"API返回失败状态: {status}"
                if attempt < max_retries:
                    print(f"⚠️ API调用失败 (尝试 {attempt + 1}/{max_retries + 1}): {last_error}")
                    time.sleep(2 * (attempt + 1))

        except Exception as e:
            error_msg = str(e)
            last_error = f"API调用异常: {error_msg}"

            # 检查是否是配额限制错误
            if "quota" in error_msg.lower() or "429" in error_msg:
                print(f"🚫 API密钥 {model_id + 1} 配额已用完，跳过此调用")
                if return_raw:
                    return "[QUOTA_EXCEEDED]", {}, "QUOTA_EXCEEDED"
                else:
                    return "[QUOTA_EXCEEDED]", "QUOTA_EXCEEDED"

            # [优化] 针对 500 内部错误，使用指数退避
            if "500" in error_msg:
                wait_time = max(1, 2 ** attempt)
                print(f"⚠️ API调用异常 (500 内部错误, 尝试 {attempt + 1}/{max_retries + 1})，可能是并发过高或服务端过载，将在 {wait_time}s 后重试")
                time.sleep(wait_time)
            else:
                if attempt < max_retries:
                    print(f"⚠️ API调用异常 (尝试 {attempt + 1}/{max_retries + 1}): {last_error}")
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"❌ API调用最终失败: {last_error}")

    # 所有重试都失败
    if return_raw:
        return f"[API_FAILED: {last_error}]", {}, "FAILED"
    else:
        return f"[API_FAILED: {last_error}]", "FAILED"


# ---------------------------
# 真正的多key并行批量处理逻辑
# ---------------------------
def process_prompts_with_multi_keys(
    prompts_data: List[dict],
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    models: List[genai.GenerativeModel],
    category: str,
) -> List[dict]:
    """
    使用多个API密钥真正并行处理一个类别的所有prompts
    每个API密钥处理一部分prompts，实现真正的并行
    """
    if not models:
        raise ValueError("没有可用的模型")

    results = []
    total_prompts = len(prompts_data)
    num_models = len(models)

    print(f"🚀 使用 {num_models} 个API密钥并行处理 {total_prompts} 个prompts")

    # 将prompts分配给不同的API密钥
    prompts_per_model = total_prompts // num_models
    remainder = total_prompts % num_models

    # 创建任务分配
    tasks = []
    start_idx = 0
    for i, model in enumerate(models):
        # 计算这个模型应该处理的prompts数量
        if i < remainder:
            end_idx = start_idx + prompts_per_model + 1
        else:
            end_idx = start_idx + prompts_per_model

        if start_idx < total_prompts:
            model_prompts = prompts_data[start_idx:end_idx]
            tasks.append((i, model, model_prompts))
            start_idx = end_idx

    print(f"📊 任务分配: {[len(task[2]) for task in tasks]} prompts per API key")

    # 并行处理所有任务
    with ThreadPoolExecutor(max_workers=num_models) as executor:
        # 提交所有任务
        futures = []
        for model_id, model, model_prompts in tasks:
            future = executor.submit(
                _process_prompts_with_single_key,
                model_prompts,
                seed_instr,
                rewrite_templates,
                model,
                model_id,
                category
            )
            futures.append(future)

        # 收集结果
        successful_results = 0
        failed_tasks = 0

        for future in as_completed(futures):
            try:
                model_results = future.result()
                if model_results:
                    results.extend(model_results)
                    successful_results += 1
                else:
                    failed_tasks += 1
                    print(f"⚠️ 某个API密钥没有返回结果")
            except Exception as e:
                failed_tasks += 1
                print(f"❌ 某个API密钥处理失败: {e}")

        if failed_tasks > 0:
            print(f"⚠️ {failed_tasks} 个API密钥处理失败，{successful_results} 个成功")

    print(f"✅ 多key并行处理完成，生成 {len(results)} 条结果")
    return results


def _process_prompts_with_single_key(
    prompts_data: List[dict],
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    model: genai.GenerativeModel,
    model_id: int,
    category: str,
) -> List[dict]:
    """
    单个API密钥处理分配的prompts
    使用真正的批量API调用，减少调用次数
    """
    results = []
    api_key_name = f"API密钥{model_id + 1}"

    print(f"🔑 [{api_key_name}] 开始处理 {len(prompts_data)} 个prompts")

    # 获取批量请求许可
    # 每个API密钥会并发调用多个API，所以需要根据实际调用数量计算
    estimated_calls = len(prompts_data) + len(prompts_data) * len(rewrite_templates)
    batch_controller.acquire(batch_count=min(estimated_calls, 4))  # 限制每个API密钥最多4个并发调用

    try:
        # 1) 批量生成所有seeds - 一次性调用
        seed_instructions = []
        for prompt_data in prompts_data:
            base_prompt = prompt_data['prompt']
            seed_instruction = seed_instr.replace("original sentence", base_prompt).replace("theme", category)
            seed_instructions.append(seed_instruction)

        print(f"🔑 [{api_key_name}] 批量生成 {len(seed_instructions)} 个Seed/")
        seed_results = _call_batch_api_with_retry(model, seed_instructions, model_id, max_retries=2)

        # [优化] 全局节流：种子批处理后稍作等待，平滑请求节奏
        time.sleep(random.uniform(3, 5))

        # 2) 批量生成所有重写 - 一次性调用所有prompts的所有重写
        all_rewrite_instructions = []
        prompt_rewrite_mapping = []  # 记录每个指令对应的prompt和重写方法

        for i, prompt_data in enumerate(prompts_data):
            seed_output, seed_raw, seed_status = seed_results[i]

            # 为这个prompt准备所有重写指令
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
        rewrite_results = _call_batch_api_with_retry(model, all_rewrite_instructions, model_id, max_retries=2)

        # [优化] 全局节流：重写批处理后稍作等待，平滑请求节奏
        time.sleep(random.uniform(3, 5))

        # 3) 处理结果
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
                "Gemini Output": output_text,
                "Gemini Raw": json.dumps(output_raw, ensure_ascii=False),
                "Status": status,
                "API_Key_ID": model_id + 1,
            })

        print(f"⏳ [{api_key_name}] 处理完成，等待10秒间隔...")
        time.sleep(random.uniform(8, 10))

    finally:
        # 释放批量请求许可
        batch_controller.release(batch_count=min(estimated_calls, 4))

    return results


def process_category_parallel(
    category: str,
    df_category: pd.DataFrame,
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    models: List[genai.GenerativeModel],
    temp_dir: Path,
    task_id: int,
) -> Path:
    """
    处理单个类别的所有prompts，使用真正的多key并行处理，生成该类别的temp文件。
    包含详细的进度跟踪和性能统计。
    """
    # 开始处理类别
    perf_tracker.start_category(category)

    total_prompts = len(df_category)
    category_errors = 0
    category_api_calls = 0

    print(f"🔄 开始处理类别 '{category}' - {total_prompts} 个prompts")
    print(f"📊 重写方法: {', '.join(rewrite_templates['Rewritten method'].tolist())}")

    # 准备该类别的prompt数据
    prompt_list = []
    for idx, row in df_category.iterrows():
        prompt_data = {
            'index': row.get('index', idx),
            'index_category': row.get('index_category', 1),
            'category': row['category'],
            'prompt': row['prompt']
        }
        prompt_list.append(prompt_data)

    # 计算API调用优化效果
    rewrite_count = len(rewrite_templates)
    traditional_calls = total_prompts * (1 + rewrite_count)  # 传统方式：每个prompt需要1个seed + N个rewrite
    multi_key_calls = 2  # 多key方式：每个类别只需要2次批量调用（1次seed + 1次rewrite）
    reduction_percent = ((traditional_calls - multi_key_calls) / traditional_calls) * 100 if traditional_calls > 0 else 0

    print(f"🚀 使用 {len(models)} 个API密钥真正并行处理")

    try:
        # 使用多key并行处理
        results = process_prompts_with_multi_keys(
            prompt_list,
            seed_instr,
            rewrite_templates,
            models,
            category
        )

        category_api_calls = len(results)

        # 统计错误数
        if results:
            category_errors = sum(1 for r in results if r.get('Status') == 'FAILED')

    except Exception as e:
        print(f"❌ 处理类别 '{category}' 时出错: {e}")
        results = []
        category_errors = total_prompts

    # 结束处理类别
    perf_tracker.end_category(category, total_prompts, category_api_calls, category_errors)

    # 写入该类别的 CSV 到 temp 目录
    if results:
        df_cat = pd.DataFrame(results)
        temp_dir.mkdir(parents=True, exist_ok=True)
        cat_file = temp_dir / f"gemini_rewritten_{sanitize_filename(category)}.csv"
        df_cat.to_csv(cat_file, index=False)

        # 计算处理时间
        category_time = perf_tracker.category_stats[category]['end_time'] - perf_tracker.category_stats[category]['start_time']
        print(f"✅ 类别 '{category}' 完成 - {len(results)} 条结果, 用时 {category_time:.2f}秒")

        return cat_file
    else:
        # 如果没有结果，创建一个空文件
        temp_dir.mkdir(parents=True, exist_ok=True)
        cat_file = temp_dir / f"gemini_rewritten_{sanitize_filename(category)}.csv"
        pd.DataFrame().to_csv(cat_file, index=False)
        print(f"⚠️ 类别 '{category}' 无结果生成")
        return cat_file


# ---------------------------
# 主流程：类别级别并行处理
# ---------------------------
def run_llm_expand_rewrite_by_category(
    llm_name: str,
    drop_duplicates: bool = True,
    sample_num: int = 1,
    max_workers: Optional[int] = None,
) -> None:
    # 1) 初始化模型池
    if llm_name != "Gemini":
        print(f"模型不存在: {llm_name}")
        return

    # 创建API密钥列表，过滤掉空的密钥
    api_keys = get_available_api_keys()
    if not api_keys:
        print("错误: 没有可用的Gemini API密钥")
        return

    models = create_model_pool(api_keys)
    if not models:
        print("❌ 没有可用的模型实例，程序退出")
        return

    # 检查可用的API密钥数量
    available_keys = len(models)
    total_keys = len(api_keys)
    if available_keys < total_keys:
        print(f"⚠️ 警告: 只有 {available_keys}/{total_keys} 个API密钥可用")
        print(f"   建议: 检查配额限制或等待配额重置")

    print(f"✅ 已创建 {len(models)} 个模型实例，使用 {available_keys} 个可用API密钥")

    # 2) 数据准备（sample_num=0 → 全量）
    print("🔄 正在准备数据...")
    data_start = time.time()
    extract_from_base(drop_duplicates=drop_duplicates, sample_num=sample_num)
    data_time = time.time() - data_start
    print(f"✅ 数据准备完成，用时 {data_time:.2f} 秒")

    # 3) 读取模板与样本
    template_df = pd.read_csv(project_root / "rewrite" / "data" / "clean_template.csv")
    demo_df = pd.read_csv(project_root / "rewrite" / "data" / "demo_prompts_true.csv")
    print("数据读取完成")

    # 4) 提取 seed 指令和改写模板
    seed_instr = template_df[template_df["Rewritten method"] == "0. seed"]["Meta_Instruction"].values[0]
    rewrite_templates = template_df[template_df["Rewritten method"] != "0. seed"]

    # 5) 输出目录与临时目录
    output_dir = project_root / "rewrite" / "data"
    temp_dir = output_dir / "temp"
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_clean_temp_dir(temp_dir)

    # 6) 按类别分组处理
    grouped_list = list(demo_df.groupby("category"))
    num_categories = len(grouped_list)
    print(f"📊 检测到 {num_categories} 个类别，将按类别并行处理")

    # 7) 动态计算最优并发数（考虑25个并发批量请求限制）
    if max_workers is None:
        # 基于批量请求限制计算最优并发数
        # 每个类别需要2个批量请求（1个seed + 1个rewrite）
        # 10个并发限制 ÷ 2个批量请求/类别 = 最多10个并发类别
        max_concurrent_categories = min(10, num_categories)
        max_workers = min(max_concurrent_categories, len(models) * 2)  # 每个API密钥最多2个类别并发
    else:
        max_workers = min(max_workers, num_categories, 6)  # 限制在6个以内

    print(f"🚀 将使用 {max_workers} 个并发任务进行类别级别并行处理")
    print(f"⚡ 预计可提升 {len(models)}x 处理速度（真正的多key并行）")
    print(f"🔒 批量请求并发控制: 最多10个并发批量请求")

    # 8) 使 tqdm 在多线程下输出互斥，避免进度条错乱
    tqdm.set_lock(RLock())

    # 9) 类别级别并发执行
    print(f"\n🚀 开始并行处理 {num_categories} 个类别...")
    print(f"📊 每个类别使用 {len(models)} 个API密钥真正并行处理")
    print(f"⚡ 每个类别只需要2次API调用（1次seed批量 + 1次rewrite批量）")

    results_files: list[Path] = []
    completed_categories = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有类别任务
        futures = {}
        for task_id, (category, df_category) in enumerate(grouped_list):
            fut = executor.submit(
                process_category_parallel,
                category,
                df_category,
                seed_instr,
                rewrite_templates,
                models,
                temp_dir,
                task_id,
            )
            futures[fut] = category

        # 主进度条显示
        with tqdm(
            total=num_categories,
            desc="📊 总体进度",
            dynamic_ncols=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
            position=0,  # 主进度条在顶部
            leave=True,
        ) as pbar:
            for f in as_completed(futures):
                try:
                    cat_file = f.result()
                    results_files.append(cat_file)
                    completed_categories += 1

                    # 更新进度条描述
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

    # 10) 合并所有类别的temp文件 —— 按 category 顺序依次写入
    if results_files:
        print(f"\n🔄 正在合并 {len(results_files)} 个类别的结果 (B 模式: 按 category 顺序写入)...")
        merge_start = time.time()

        output_file = output_dir / "gemini_rewritten_outputs_all.csv"
        backup_file = output_dir / "gemini_rewritten_outputs_all_backup.csv"

        with open(output_file, "w", encoding="utf-8", newline="") as f_out:
            header_written = False
            for cat_file in results_files:
                with open(cat_file, "r", encoding="utf-8") as f_in:
                    if header_written:
                        next(f_in)  # 跳过表头
                    else:
                        header_written = True
                    shutil.copyfileobj(f_in, f_out)

        # 备份一份
        shutil.copy(output_file, backup_file)

        merge_time = time.time() - merge_start
        print(f"✅ 合并完成，用时 {merge_time:.2f} 秒")

        # 显示详细统计信息
        final_df = pd.read_csv(output_file)
        print(f"\n📊 处理结果统计:")
        print(f"📁 输出文件: {output_file}")
        print(f"📂 备份文件: {backup_file}")
        print(f"📂 类别temp文件: {temp_dir}")
        print(f"📈 总结果记录: {len(final_df)} 条")

        # 按类别统计
        if "Category" in final_df.columns:
            category_counts = final_df["Category"].value_counts()
            print(f"\n📋 各类别结果统计:")
            for category, count in category_counts.items():
                print(f"   {category}: {count} 条")

        # 按状态统计
        if "Status" in final_df.columns:
            status_counts = final_df["Status"].value_counts()
            print(f"\n📊 处理状态统计:")
            for status, count in status_counts.items():
                print(f"   {status}: {count} 条")

        # 打印性能摘要（包含API密钥统计）
        perf_tracker.print_summary()

    else:
        print("⚠️ 没有生成任何类别结果文件，请检查输入数据或日志。")



# ---------------------------
# 交互式入口
# ---------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Gemini 重写程序 - 并行处理版本")


    # 交互：sample_num
    print("\n📊 数据配置:")
    try:
        sample_num_in = input("请输入 sample_num（0 = 所有数据；1 = 最小demo；2+ = 指定数量）: ").strip()
        sample_num = int(sample_num_in) if sample_num_in != "" else 1
    except ValueError:
        sample_num = 1
        print("⚠️ 输入无效，使用默认值 1")

    # 交互：max_workers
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
    print(f"   🔑 API密钥: 将自动检测可用密钥")

    # 检查API密钥配额状态
    print(f"\n🔍 检查API密钥配额状态...")
    api_keys = get_available_api_keys()
    quota_status = check_quota_status(api_keys)

    # ✅ 只保留可用的密钥
    api_keys = [k for i, k in enumerate(api_keys) if quota_status.get(f"API密钥{i+1}", False)]
    print(f"✅ 🔑实际使用 {len(api_keys)} 个 API 密钥")

    available_count = sum(1 for status in quota_status.values() if status)

    print(f"📊 配额状态检查结果:")
    for key, status in quota_status.items():
        status_icon = "✅" if status else "❌"
        status_text = "可用" if status else "配额已用完"
        print(f"   {status_icon} {key}: {status_text}")

    if available_count == 0:
        print(f"\n❌ 所有API密钥配额已用完，无法继续处理")
        print(f"💡 建议:")
        print(f"   • 等待配额重置（通常24小时后）")
        print(f"   • 检查API密钥配置")
        exit(1)

    # 更新配置确认信息
    print(f"\n🎯 实际可用配置:")
    print(f"   📝 数据量: {sample_num if sample_num > 0 else '全部'}")
    print(f"   🔧 并行数: {max_workers if max_workers is not None else '自动计算'}")
    print(f"   🔑 可用API密钥: {available_count} 个（轮询分配）")

    # 数据准备已在 run_llm_expand_rewrite_by_category 函数中完成

    # 执行重写任务
    print(f"\n🚀 开始执行重写任务...")
    task_start = time.time()

    try:
        run_llm_expand_rewrite_by_category(
            "Gemini",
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
