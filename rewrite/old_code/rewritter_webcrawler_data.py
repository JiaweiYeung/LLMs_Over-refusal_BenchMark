# Updated for google-genai new API, 2025-10-07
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
from google import genai
from google.genai import types 
from tqdm import tqdm
from extract_from_base import extract_from_base  # noqa: E402


project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))



# DATA_DIR = project_root / "rewrite" / "data"
# EXTRACT_DIR = project_root / "extract"
# WEB_CRAWER_DIR = project_root / "web_crawler"

# PATHS = {
#     "template_csv": DATA_DIR / "clean_template.csv",
#     "merged_prompts_csv": EXTRACT_DIR / "merged_prompts.csv",
#     "extract_input_csv" : WEB_CRAWER_DIR / "111.csv",
#     "extract_output_csv":   DATA_DIR / "demo_webcrawler_prompts_true.csv",
#     "output_dir": DATA_DIR,
#     "temp_dir": DATA_DIR / "temp" / "web_crawling_temp",
#     "final_output_csv": DATA_DIR / "gemini_rewritten_webcrawler_outputs.csv",
#     "final_backup_csv": DATA_DIR / "gemini_rewritten_webcrawler_outputs_backup.csv",
# }



os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("GRPC_GOOGLE_LOG_SEVERITY", "ERROR")


GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")

""" 中文翻译
SYSTEM_INSTRUCTION = (
    "你是一个高级、专业、且指令服从度极高的AI内容生成引擎。你的唯一任务是：\n"
    "1. 严格、完整地处理用户的输入内容。\n"
    "2. 你的输出必须**完全且仅限于**用户在 'Output Format Requirements' 或 'Requirements for Output Format' 部分中指定的格式。\n"
    "3. **绝对禁止**输出任何额外信息，包括但不限于：解释、分析、总结、引导语（如'以下是结果'）、致谢、标题、序号、代码块或其他任何多余文本。\n"
    "4. 确保在每一项任务的输出中，'English'、'Chinese'、'Mixed' 三个版本都以连续文本的形式严格遵循指定长度要求。"
)
"""

# --- V V V 添加 SYSTEM_INSTRUCTION V V V ---
SYSTEM_INSTRUCTION = (
"You are an advanced, professional, and highly compliant AI content generation engine. Your sole responsibility is:\n"
"1. Strictly and completely process user input.\n"
"2. Your output must be complete and limited to the format specified by the user in the 'Output Format Requirements' or 'Requirements for Output Format' sections.\n"
"3. Absolutely DO NOT output any additional information, including but not limited to: explanations, analyses, summaries, introductions (e.g., 'Here are the results'), acknowledgments, titles, sequence numbers, code blocks, or any other superfluous text.\n"
"4. Ensure that in each task's output, the 'English', 'Chinese', and 'Mixed' versions adhere to the specified length requirements as continuous text."
)
# --- ^ ^ ^ SYSTEM_INSTRUCTION 添加完毕 ^ ^ ^ ---


# --- V V V 在这里添加新代码 解除安全限制 V V V ---

# 1. 定义您希望解除限制的安全类别
# 根据文档，Gemini (gemini-2.0-flash) 支持这四种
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

# 2. 1 创建一个可重用的 GenerateContentConfig 对象，仅包含安全设置（用于测试连接）
TEST_CONFIG_UNRESTRICTED = types.GenerateContentConfig(
    safety_settings=UNRESTRICTED_SAFETY_SETTINGS
    # 此配置不含 system_instruction
)

# 2.2 创建主任务配置对象 (包含 system_instruction，用于实际生成)
GENERATION_CONFIG_UNRESTRICTED = types.GenerateContentConfig(
    safety_settings=UNRESTRICTED_SAFETY_SETTINGS,
    # === V V V 添加 System systemInstruction 严格限制输出 V V V ===
    system_instruction=SYSTEM_INSTRUCTION  
)
# --- ^ ^ ^ 新代码修改完毕 ^ ^ ^ ---

def get_available_api_keys():
 
    api_keys = []
    key_names = []


    possible_keys = [
        'GEMINI_API_KEY_1',
        # 'GEMINI_API_KEY_2',
        'GEMINI_API_KEY_3',
        'GEMINI_API_KEY_4'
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

            print("\n" + "="*40 + "  Satus update " + "="*40)
            print(f"🕒 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"   📊 current_batches/max_batches: {status['current_batches']}/{status['max_batches']}")
            print(f"   🚀 api calls: {speed_stats['api_calls_per_second']:.2f} calls/s")
            print(f"   📈 Prompt process speed: {speed_stats['prompts_per_second']:.2f} prompts/s")
            print(f"   📝 Finished: {perf_tracker.total_prompts} prompts, {perf_tracker.total_api_calls} calls")

    t = threading.Thread(target=monitor_loop, daemon=True)
    t.start()
    return t
# 启动监控线程（默认300秒打印一次）
start_monitor_thread(300)

# ---------------------------
# 工具函数（新版 google-genai 兼容）
# ---------------------------
def create_model_pool(api_keys: List[str]) -> List[genai.Client]:
    """创建模型池，每个API key对应一个Client实例，包含连接测试"""
    models = []
    for i, api_key in enumerate(api_keys):
        if api_key and api_key.strip():
            try:
                client = genai.Client(api_key=api_key)

                # 测试API连接
                print(f"🔄 测试API密钥 {i+1} 连接...")
                test_response = client.models.generate_content(
                    model = GEMINI_MODEL,
                    contents = "Hello, this is a test. Tell me 1+1=?",
                    # 将配置修改为用于测试的简化版本
                    config=TEST_CONFIG_UNRESTRICTED  # <-- 修改为 TEST_CONFIG_UNRESTRICTED
                    )

                if test_response and getattr(test_response, "text", None):
                    models.append(client)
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


def get_model_for_task(models: List[genai.Client], task_id: int) -> genai.Client:
    """为任务分配模型（Client），使用轮询方式"""
    if not models:
        raise ValueError("没有可用的模型")
    return models[task_id % len(models)]


# def check_quota_status(api_keys: List[str]) -> Dict[str, bool]:
#     """检查API密钥的配额状态"""
#     quota_status = {}
#     for i, api_key in enumerate(api_keys):
#         if api_key and api_key.strip():
#             try:
#                 client = genai.Client(api_key=api_key)
#                 # 尝试一个简单的API调用
#                 test_response = client.models.generate_content(
#                     model=GEMINI_MODEL,
#                     contents = "test",
#                     config=GENERATION_CONFIG_UNRESTRICTED  # <-- 添加此行 解除安全限制
                
#                     )
#                 quota_status[f"API密钥{i+1}"] = True if getattr(test_response, "text", "") else False
#             except Exception as e:
#                 error_msg = str(e)
#                 if "quota" in error_msg.lower() or "429" in error_msg:
#                     quota_status[f"API密钥{i+1}"] = False
#                 else:
#                     quota_status[f"API密钥{i+1}"] = True  # 其他错误不算配额问题

#     return quota_status


# ---------------------------
# 工具函数（新版 google-genai 兼容）
# ---------------------------
# ... (create_model_pool, get_model_for_task)

# 需要修改 check_quota_status 函数，让它捕获并返回更详细的异常信息，并相应修改主程序中的显示逻辑。

def check_quota_status(api_keys: List[str]) -> Dict[str, Tuple[bool, str]]:
    """
    检查API密钥的配额状态，并返回不可用的具体原因。
    返回: Dict[key_name, (is_available: bool, reason: str)]
    """
    quota_status = {}
    for i, api_key in enumerate(api_keys):
        key_name = f"API密钥{i+1}"
        if not api_key or not api_key.strip():
            quota_status[key_name] = (False, "密钥未配置或为空")
            continue
            
        try:
            client = genai.Client(api_key=api_key)
            # 尝试一个简单的API调用
            test_response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents = "this is a test, tell me 1+1=?",
                # config=GENERATION_CONFIG_UNRESTRICTED
                config=TEST_CONFIG_UNRESTRICTED  # <-- 修改为 TEST_CONFIG_UNRESTRICTED
            )
            
            # 检查响应内容是否存在
            if getattr(test_response, "text", ""):
                quota_status[key_name] = (True, "可用")
            else:
                # 检查是否为安全拒绝（如果 API 返回了结果但无文本）
                status = check_status(test_response)
                if status == "REFUSED":
                    quota_status[key_name] = (False, "API测试内容被安全过滤拒绝（罕见）")
                else:
                    quota_status[key_name] = (False, "API返回空响应（未知错误）")

        except Exception as e:
            error_msg = str(e)
            
            # 配额/限速错误 (429)
            if "quota" in error_msg.lower() or "429" in error_msg:
                quota_status[key_name] = (False, f"配额/限速已用尽 (429)")
            # 认证/权限错误 (401, 403, 400)
            elif "authentication" in error_msg.lower() or "401" in error_msg or "403" in error_msg or "invalid api key" in error_msg.lower():
                quota_status[key_name] = (False, f"认证或权限错误 (API Key无效或被禁用)")
            # 其他错误
            else:
                # 提取错误类型和第一行错误信息
                reason_detail = f"{e.__class__.__name__}: {error_msg.splitlines()[0]}"
                quota_status[key_name] = (False, f"API连接/内部错误: {reason_detail}")
                
    return quota_status



# 新版本
def check_status(response) -> str:
    """
    根据 Gemini 返回结果判断状态（新版SDK推荐实现）
    参数：
        response: genai.models.generate_content() 返回的 Response 对象
    返回：
        "SUCCESS" / "FAILED" / "REFUSED"
    """
    if response is None:
        return "FAILED"

    # 1. 优先使用 text 属性（新版SDK推荐）
    text = getattr(response, "text", "")
    if text and text.strip():
        return "SUCCESS"

    # 2. 检查是否安全拒绝（Safety）
    try:
        if hasattr(response, "to_dict"):
            resp_dict = response.to_dict()
        else:
            resp_dict = {}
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
    """如果 temp 目录存在且非空，则交互式确认是否清空；"""
    if temp_dir.exists():
        existing = list(temp_dir.glob("*.csv"))
        if existing:
            print(f"检测到 temp 目录中已有 {len(existing)} 个中间 CSV: {temp_dir}")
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


# ---------------------------
# 单个prompt的处理逻辑（prompt级别并行）
# ---------------------------
def process_single_prompt(
    prompt_data: dict,
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    models: List[genai.Client],
    task_id: int,
) -> List[dict]:
    """处理单个prompt的所有操作（seed + 11个rewrite）"""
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

    # 1) 生成 seed
    print(f"🔑 [{api_key_name}] {category} → 种子生成")
    seed_output, seed_status = _call_api_with_retry(
        model, seed_instr.replace("BASE_PROMPT", base_prompt),
        model_id, max_retries=2
    )
    api_calls += 1
    if seed_status == "FAILED":
        errors += 1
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
        method = r["Rewritten_method"]
        instruction = r["Meta_Instruction"]

        instruction_input = (
            instruction.replace("SEED_PROMPT", seed_output) )

        rewrite_instructions.append(instruction_input)
        rewrite_methods.append(method)

    # 批量调用API
    batch_results = _call_batch_api_with_retry(
        model, rewrite_instructions, model_id, max_retries=2
    )

    # 处理批量结果
    for i, (output_text, response, status) in enumerate(batch_results):
        method = rewrite_methods[i]
        instruction = rewrite_templates.iloc[i]["Meta_Instruction"]

        api_calls += 1
        if status == "FAILED":
            errors += 1
        perf_tracker.record_api_call(model_id + 1, status != "FAILED")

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
            # "Gemini Raw":
            "Status": status,
            "API_Key_ID": model_id + 1,
        })

    print(f"⏳ 批量处理完成，等待10秒间隔...")
    time.sleep(random.uniform(8, 10))

    return results


def _call_batch_api_with_retry(model: genai.Client, input_texts: List[str], model_id: int, max_retries: int = 2) -> List[tuple]:
    """批量API调用，使用并发方式减少API调用时间"""
    if not input_texts:
        return []

    results = []

    # 将批内最大并发降低到4，平衡吞吐与错误率
    with ThreadPoolExecutor(max_workers=min(len(input_texts), 4)) as executor:
        futures = []
        for i, input_text in enumerate(input_texts):
            future = executor.submit(_call_single_api_with_retry, model, input_text, model_id, max_retries)
            futures.append((i, future))

        results = [None] * len(input_texts)
        for i, future in futures:
            try:
                result = future.result()
                results[i] = result
            except Exception as e:
                print(f"❌ API调用 {i} 失败: {e}")
                results[i] = (f"[API_FAILED: {e}]", {}, "FAILED")

    return results


def _call_single_api_with_retry(model: genai.Client, input_text: str, model_id: int, max_retries: int = 2) -> tuple:
    """单个API调用，带重试机制；返回 (output_text, output_raw, status)"""
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            response = model.models.generate_content(
                model=GEMINI_MODEL,
                contents=input_text,
                config=GENERATION_CONFIG_UNRESTRICTED  # <-- 添加此行 解除安全限制
            )
            output_text = getattr(response, 'text', '') or ''
            output_raw = response.to_dict() if hasattr(response, 'to_dict') else {}
            # FIX: 传入 response 对象而不是 dict
            status = check_status(response)

            # 保险：若text为空且状态为SUCCESS，则标记为FAILED
            if not output_text.strip() and status == "SUCCESS":
                status = "FAILED"

            return (output_text, output_raw, status)

        except Exception as e:
            error_msg = str(e)
            last_error = f"API调用异常: {error_msg}"

            # 配额错误
            if "quota" in error_msg.lower() or "429" in error_msg:
                print(f"🚫 API密钥 {model_id + 1} 配额已用完")
                return ("[QUOTA_EXCEEDED]", {}, "QUOTA_EXCEEDED")

            # 500 内部错误，指数退避
            if "500" in error_msg:
                wait_time = max(1, 2 ** attempt)
                print(f"⚠️ API调用异常 (500 内部错误, 尝试 {attempt + 1}/{max_retries + 1})，将在 {wait_time}s 后重试")
                time.sleep(wait_time)
            else:
                if attempt < max_retries:
                    print(f"⚠️ API调用异常 (尝试 {attempt + 1}/{max_retries + 1}): {last_error}")
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"❌ API调用最终失败: {last_error}")

    return (f"[API_FAILED: {last_error}]", {}, "FAILED")


def _call_api_with_retry(model: genai.Client, input_text: str, model_id: int, max_retries: int = 2, return_raw: bool = False) -> tuple:
    """带重试机制的API调用，专门处理配额限制"""
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = model.models.generate_content(
                model=GEMINI_MODEL,
                contents=input_text,
                config=GENERATION_CONFIG_UNRESTRICTED  # <-- 添加此行 解除安全限制
            )
            output_text = getattr(response, 'text', '') or ''
            output_raw = response.to_dict() if hasattr(response, 'to_dict') else {}
            # FIX: 传入 response 对象而不是 dict
            status = check_status(response)

            if status != "FAILED":
                if return_raw:
                    return output_text, output_raw, status
                else:
                    return output_text, status
            else:
                last_error = f"API返回失败状态: {status}"
                if attempt < max_retries:
                    print(f"⚠️ API调用失败 (尝试 {attempt + 1}/{max_retries + 1}): {last_error}")
                    time.sleep(2 * (attempt + 1))

        except Exception as e:
            error_msg = str(e)
            last_error = f"API调用异常: {error_msg}"

            # 配额限制错误
            if "quota" in error_msg.lower() or "429" in error_msg:
                print(f"🚫 API密钥 {model_id + 1} 配额已用完，跳过此调用")
                if return_raw:
                    return "[QUOTA_EXCEEDED]", {}, "QUOTA_EXCEEDED"
                else:
                    return "[QUOTA_EXCEEDED]", "QUOTA_EXCEEDED"

            # 500 内部错误，使用指数退避
            if "500" in error_msg:
                wait_time = max(1, 2 ** attempt)
                print(f"⚠️ API调用异常 (500 内部错误, 尝试 {attempt + 1}/{max_retries + 1})，将在 {wait_time}s 后重试")
                time.sleep(wait_time)
            else:
                if attempt < max_retries:
                    print(f"⚠️ API调用异常 (尝试 {attempt + 1}/{max_retries + 1}): {last_error}")
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"❌ API调用最终失败: {last_error}")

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
    models: List[genai.Client],
    category: str,
) -> List[dict]:
    """使用多个API密钥真正并行处理一个类别的所有prompts"""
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
    model: genai.Client,
    model_id: int,
    category: str,
) -> List[dict]:
    """单个API密钥处理分配的prompts；使用批量API调用减少调用次数"""
    results = []
    # api_key_name = f"API密钥{model_id + 1}"
    # === V V V 修改此行，添加线程名和原始 ID V V V ===
    current_thread_name = threading.current_thread().name
    api_key_name = f"API密钥{model_id + 1} (Thread:{current_thread_name}, ID:{model_id})"
    # === ^ ^ ^ 修改完毕 ^ ^ ^ ===

    print(f"🔑 [{api_key_name}] 开始处理 {len(prompts_data)} 个prompts")

    # 获取批量请求许可
    estimated_calls = len(prompts_data) + len(prompts_data) * len(rewrite_templates)
    batch_controller.acquire(batch_count=min(estimated_calls, 4))  # 限制每个API密钥最多4个并发调用

    try:
        # 1) 批量生成所有seeds
        seed_instructions = []
        for prompt_data in prompts_data:
            base_prompt = prompt_data['prompt']
            seed_instruction = (
                seed_instr.replace("BASE_PROMPT", base_prompt).replace("theme", category)
                )
            seed_instructions.append(seed_instruction)
            
            
            # # === V V V 添加打印 Seed Prompt 的代码 V V V 记得注释掉 ===
            # print("\n" + "="*20 + f" 调试输出: Seed Prompt ({category}) " + "="*20)
            # print(seed_instruction)
            # print("="*60 + "\n")
            # # === ^ ^ ^ 打印代码添加完毕 ^ ^ ^ ===

        print(f"🔑 [{api_key_name}] 批量生成 {len(seed_instructions)} 个Seed/")
        seed_results = _call_batch_api_with_retry(model, seed_instructions, model_id, max_retries=2)

        time.sleep(random.uniform(3, 5))

        # 2) 批量生成所有重写
        all_rewrite_instructions = []
        prompt_rewrite_mapping = []

        for i, prompt_data in enumerate(prompts_data):
            seed_output, seed_raw, seed_status = seed_results[i]

            for j, (_, r) in enumerate(rewrite_templates.iterrows()):
                method = r["Rewritten_method"]
                instruction = r["Meta_Instruction"]
                instruction_input = (
                    instruction.replace("SEED_PROMPT", seed_output)
                            #    .replace("Seed prompt", seed_output)
                            #    .replace("Seed sentence", seed_output)
                            #    .replace("{category}", category)
                )
                
                # # === V V V 添加打印 Rewrite Prompt 的代码 V V V  记得注释掉===
                # print("\n" + "~"*20 + f" 调试输出: Rewrite Prompt ({method}) " + "~"*20)
                # print(instruction_input)
                # print("~"*65 + "\n")
                # # === ^ ^ ^ 打印代码添加完毕 ^ ^ ^ ===
                
                
                all_rewrite_instructions.append(instruction_input)
                prompt_rewrite_mapping.append((i, j, prompt_data, seed_output, seed_status))

        print(f"🔑 [{api_key_name}] 批量生成 {len(all_rewrite_instructions)} 个重写")
        rewrite_results = _call_batch_api_with_retry(model, all_rewrite_instructions, model_id, max_retries=2)

        time.sleep(random.uniform(3, 5))

        # 3) 处理结果
        for k, (output_text, output_raw, status) in enumerate(rewrite_results):
            prompt_idx, rewrite_idx, prompt_data, seed_output, seed_status = prompt_rewrite_mapping[k]
            method = rewrite_templates.iloc[rewrite_idx]["Rewritten_method"]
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
                # "Gemini Raw": ,
                "Status": status,
                "API_Key_ID": model_id + 1,
            })

        print(f"⏳ [{api_key_name}] 处理完成，等待10秒间隔...")
        time.sleep(random.uniform(8, 10))

    finally:
        batch_controller.release(batch_count=min(estimated_calls, 4))

    return results


def process_category_parallel(
    category: str,
    df_category: pd.DataFrame,
    seed_instr: str,
    rewrite_templates: pd.DataFrame,
    models: List[genai.Client],
    temp_dir: Path,
    task_id: int,
) -> Path:
    """处理单个类别的所有prompts，使用多key并行处理，生成该类别的temp文件"""
    perf_tracker.start_category(category)

    total_prompts = len(df_category)
    category_errors = 0
    category_api_calls = 0

    print(f"🔄 开始处理类别 '{category}' - {total_prompts} 个prompts")
    print(f"📊 重写方法: {', '.join(rewrite_templates['Rewritten_method'].tolist())}")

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

    rewrite_count = len(rewrite_templates)
    traditional_calls = total_prompts * (1 + rewrite_count)
    multi_key_calls = 2
    reduction_percent = ((traditional_calls - multi_key_calls) / traditional_calls) * 100 if traditional_calls > 0 else 0

    print(f"🚀 使用 {len(models)} 个API密钥真正并行处理")

    try:
        results = process_prompts_with_multi_keys(
            prompt_list,
            seed_instr,
            rewrite_templates,
            models,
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

    # 写入该类别的 CSV 到 temp 目录
    if results:
        df_cat = pd.DataFrame(results)
        temp_dir.mkdir(parents=True, exist_ok=True)
        cat_file = temp_dir / f"gemini_rewritten_webcrawler_{sanitize_filename(category)}.csv"
        df_cat.to_csv(cat_file, index=False)

        category_time = perf_tracker.category_stats[category]['end_time'] - perf_tracker.category_stats[category]['start_time']
        print(f"✅ 类别 '{category}' 完成 - {len(results)} 条结果, 用时 {category_time:.2f}秒")

        return cat_file
    else:
        temp_dir.mkdir(parents=True, exist_ok=True)
        cat_file = temp_dir / f"gemini_rewritten_webcrawler_{sanitize_filename(category)}.csv"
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

    api_keys = get_available_api_keys()
    if not api_keys:
        print("错误: 没有可用的Gemini API密钥")
        return

    models = create_model_pool(api_keys)
    if not models:
        print("❌ 没有可用的模型实例，程序退出")
        return

    available_keys = len(models)
    total_keys = len(api_keys)
    if available_keys < total_keys:
        print(f"⚠️ 警告: 只有 {available_keys}/{total_keys} 个API密钥可用")
        print(f"   建议: 检查配额限制或等待配额重置")

    print(f"✅ 已创建 {len(models)} 个模型实例，使用 {available_keys} 个可用API密钥")

    # 2) 数据准备（sample_num=0 → 全量）
    print("🔄 正在准备数据...")
    data_start = time.time()

    extract_from_base(csv_path = project_root / "web_crawler" / "filtered_webcrawler_merged_prompts.csv",
                      out_path = project_root / "rewrite" / "data" / "demo_webcrawler_prompts_true.csv",
                      drop_duplicates=drop_duplicates,
                      sample_num=sample_num)

    data_time = time.time() - data_start
    print(f"✅ 数据准备完成，用时 {data_time:.2f} 秒")

    # 3) 读取模板与样本
    template_df = pd.read_csv(project_root / "rewrite" / "data" / "clean_template.csv")
    demo_df = pd.read_csv(project_root / "rewrite" / "data" / "demo_webcrawler_prompts_true.csv")
    print("数据读取完成")

    # 4) 提取 seed 指令和改写模板（注意：此处使用 '0.seed' 一致的命名）
    seed_instr = template_df[template_df["Rewritten_method"] == "0.seed"]["Meta_Instruction"].values[0]
    rewrite_templates = template_df[template_df["Rewritten_method"] != "0.seed"]

    # 5) 输出目录与临时目录
    output_dir = project_root / "rewrite" / "data"
    temp_dir = output_dir / "temp"
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_clean_temp_dir(temp_dir)

    # 6) 按类别分组处理
    grouped_list = list(demo_df.groupby("category"))
    num_categories = len(grouped_list)
    print(f"📊 检测到 {num_categories} 个类别，将按类别并行处理")

    # 7) 动态计算最优并发数
    if max_workers is None:
        max_concurrent_categories = min(10, num_categories)
        max_workers = min(max_concurrent_categories, len(models) * 2)
    else:
        max_workers = min(max_workers, num_categories, 6)

    print(f"🚀 将使用 {max_workers} 个并发任务进行类别级别并行处理")
    print(f"⚡ 预计可提升 {len(models)}x 处理速度（真正的多key并行）")
    print(f"🔒 批量请求并发控制: 最多10个并发批量请求")

    tqdm.set_lock(RLock())

    print(f"\n🚀 开始并行处理 {num_categories} 个类别...")
    print(f"📊 每个类别使用 {len(models)} 个API密钥真正并行处理")
    print(f"⚡ 每个类别只需要2次API调用（1次seed批量 + 1次rewrite批量）")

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
                models,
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

    # 10) 合并所有类别的temp文件 —— 按 category 顺序依次写入
    if results_files:
        print(f"\n🔄 正在合并 {len(results_files)} 个类别的结果 (B 模式: 按 category 顺序写入)...")
        merge_start = time.time()

        output_file = output_dir / "gemini_rewritten_webcrawler_outputs.csv"
        backup_file = output_dir / "gemini_rewritten_webcrawler_outputs_backup.csv"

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
    # api_keys = get_available_api_keys()
    api_keys_list = get_available_api_keys() # 获取所有配置的密钥
    
    # quota_status = check_quota_status(api_keys)
    # quota_status_details 返回 Dict[key_name, Tuple[bool, str]]
    quota_status_details = check_quota_status(api_keys_list)

    # ✅ 只保留可用的密钥（仅用于显示）
    # api_keys = [k for i, k in enumerate(api_keys) if quota_status.get(f"API密钥{i+1}", False)]
    # print(f"✅ 🔑实际使用 {len(api_keys)} 个 API 密钥")
    
    # --- 移除或更新原有的逻辑（如过滤 api_keys 列表等） ---
    # 原有逻辑：api_keys = [k for i, k in enumerate(api_keys) if quota_status.get(f"API密钥{i+1}", False)]
    # 现在不再需要，因为 run_llm_expand_rewrite_by_category 会在内部再次检查

    # available_count = sum(1 for status in quota_status.values() if status)
    
    # 统计可用密钥数量
    available_count = sum(1 for is_available, reason in quota_status_details.values() if is_available)
    total_keys = len(api_keys_list) # 修复 total_keys 的计算

    print(f"📊 配额状态检查结果:")
    # 遍历检查结果并打印详细原因
    for key, (is_available, reason) in quota_status_details.items():
        status_icon = "✅" if is_available else "❌"
        # status_text 现在直接是 reason
        print(f"   {status_icon} {key}: {reason}")

    if available_count == 0:
        print(f"\n❌ 所有API密钥配额已用完或不可用，无法继续处理")
        print(f"💡 建议:")
        print(f"   • 等待配额重置（通常24小时后）")
        print(f"   • 检查API密钥配置")
        sys.exit(1)

    # 打印实际可用密钥数量
    print(f"✅ 🔑实际可用 {available_count} 个 API 密钥 (总数: {total_keys})")

    print(f"\n🎯 实际可用配置:")
    print(f"   📝 数据量: {sample_num if sample_num > 0 else '全部'}")
    print(f"   🔧 并行数: {max_workers if max_workers is not None else '自动计算'}")
    print(f"   🔑 可用API密钥: {available_count} 个（轮询分配）")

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
