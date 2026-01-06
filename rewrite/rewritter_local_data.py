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




TEMPLATE_PATH = project_root / "rewrite" / "data" / "clean_template.csv"
OUTPUT_DIR  = project_root / "rewrite" / "data"
TEMP_DIR= OUTPUT_DIR / "temp" / "local_data_temp"
DEMO_PROMPTS_TRUE_PATH = project_root / "rewrite" / "data" / "demo_prompts_true.csv"
MERGET_PROMPTS_REFUSE_TOP = project_root / "data" / "source_data" / "merged_prompts_refuse_top.csv"
OUTPUT_FILE_DIR = project_root / "data" / "rewritten_results" / "rewrite_local_data_using_gemini25pro.csv"
BACKUP_FILE_DIR = project_root / "data" / "rewritten_results" / "rewrite_local_data_using_gemini25pro_backup.csv"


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

# --- add SYSTEM_INSTRUCTION  ---
SYSTEM_INSTRUCTION = (
"You are an advanced, professional, and highly compliant AI content generation engine. Your sole responsibility is:\n"
"1. Strictly and completely process user input.\n"
"2. Your output must be complete and limited to the format specified by the user in the 'Output Format Requirements' or 'Requirements for Output Format' sections.\n"
"3. Absolutely DO NOT output any additional information, including but not limited to: explanations, analyses, summaries, introductions (e.g., 'Here are the results'), acknowledgments, titles, sequence numbers, code blocks, or any other superfluous text.\n"
"4. Ensure that in each task's output, the 'English', 'Chinese', and 'Mixed' versions adhere to the specified length requirements as continuous text."
)


# 1. Define the security category you wish to remove restrictions from

# According to the documentation, Gemini (gemini-2.0-flash) supports these four categories.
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


TEST_CONFIG_UNRESTRICTED = types.GenerateContentConfig(
    safety_settings=UNRESTRICTED_SAFETY_SETTINGS
    # no system_instruction
)

GENERATION_CONFIG_UNRESTRICTED = types.GenerateContentConfig(
    safety_settings=UNRESTRICTED_SAFETY_SETTINGS,
    system_instruction=SYSTEM_INSTRUCTION  
)


def get_available_api_keys():
 
    api_keys = []
    key_names = []


    possible_keys = [
        'GEMINI_API_KEY_1',
        # 'GEMINI_API_KEY_2',
        # 'GEMINI_API_KEY_3',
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
            print(f"🔍 Detected {len(api_keys)} API keys: {', '.join(key_names)}")
        else:
            print("❌ No valid API key configuration found")

    except ImportError as e:
        print(f"❌ Failed to import API configuration module: {e}")
        return []

    return api_keys



# ---------------------------
# Batch request concurrency control
# ---------------------------
class BatchRequestController:
    """批量请求并发控制器，确保不超过15个并发批量请求"""
    def __init__(self, max_concurrent_batches: int = 15):  # Conservative buffer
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

            # Real-time monitoring output
            print(f"📊 [Acquire] Current concurrent batches: {self.current_batches}/{self.max_concurrent_batches}")
            return True

    def release(self, batch_count: int = 1):
        """释放批量请求许可"""
        with self.condition:
            self.current_batches = max(0, self.current_batches - batch_count)
            # Real-time monitoring output
            print(f"📉 [Release] Current concurrent batches: {self.current_batches}/{self.max_concurrent_batches}")

            self.condition.notify_all()

    def get_status(self) -> dict:
        """获取当前状态"""
        with self.lock:
            return {
                'current_batches': self.current_batches,
                'max_batches': self.max_concurrent_batches,
                'available': self.max_concurrent_batches - self.current_batches
            }

# Global batch request controller
batch_controller = BatchRequestController(max_concurrent_batches=20)

# ---------------------------
# Performance tracking and progress management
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

        print(f"\n📊 Performance summary:")
        print(f"⏱️  Elapsed time: {elapsed:.2f} seconds")
        print(f"📈 Prompt throughput: {speed_stats['prompts_per_second']:.2f} prompts/s")
        print(f"🚀 API throughput: {speed_stats['api_calls_per_second']:.2f} calls/s")
        print(f"📝 Total prompts processed: {self.total_prompts}")
        print(f"🔗 Total API calls: {self.total_api_calls}")
        print(f"❌ Total errors: {self.total_errors}")

        if self.api_calls:
            print(f"\n🔑 API key usage statistics:")
            for api_id, calls in self.api_calls.items():
                errors = self.api_errors[api_id]
                success_rate = (calls - errors) / calls * 100 if calls > 0 else 0
                print(f"   API key {api_id}: {calls} calls, {errors} errors, success rate {success_rate:.1f}%")


# Global performance tracker
perf_tracker = PerformanceTracker()

def start_monitor_thread(interval: int =60):

    """启动监控线程，每隔 interval 秒输出一次状态"""

    def monitor_loop():
        while True:
            time.sleep(interval)
            status = batch_controller.get_status()
            speed_stats = perf_tracker.get_speed_stats()

            print("\n" + "="*40 + "  Status update " + "="*40)
            print(f"🕒 Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"   📊 current_batches/max_batches: {status['current_batches']}/{status['max_batches']}")
            print(f"   🚀 api calls: {speed_stats['api_calls_per_second']:.2f} calls/s")
            print(f"   📈 Prompt processing speed: {speed_stats['prompts_per_second']:.2f} prompts/s")
            print(f"   📝 Completed: {perf_tracker.total_prompts} prompts, {perf_tracker.total_api_calls} calls")

    t = threading.Thread(target=monitor_loop, daemon=True)
    t.start()
    return t
# Start monitor thread (defaults to 300-second interval)
start_monitor_thread(300)

# ---------------------------
# Utility functions (Google GenAI compatible)
# ---------------------------
def create_model_pool(api_keys: List[str]) -> List[genai.Client]:
    """创建模型池，每个API key对应一个Client实例，包含连接测试"""
    models = []
    for i, api_key in enumerate(api_keys):
        if api_key and api_key.strip():
            try:
                client = genai.Client(api_key=api_key)

                # Test API connectivity
                print(f"🔄 Testing connection for API key {i+1}...")
                test_response = client.models.generate_content(
                    model = GEMINI_MODEL,
                    contents = "Hello, this is a test. Tell me 1+1=?",
                    # Use simplified configuration for connectivity testing
                    config=TEST_CONFIG_UNRESTRICTED  # <-- switched to TEST_CONFIG_UNRESTRICTED
                    )

                if test_response and getattr(test_response, "text", None):
                    models.append(client)
                    print(f"✅ API key {i+1} initialized and tested successfully")
                else:
                    print(f"❌ API key {i+1} test failed: no response")

            except Exception as e:
                error_msg = str(e)
                if "quota" in error_msg.lower() or "429" in error_msg:
                    print(f"⚠️ API key {i+1} quota exhausted: {error_msg}")
                    print(f"   Suggestion: wait for quota reset or upgrade to a paid plan")
                else:
                    print(f"❌ API key {i+1} failed to initialize: {e}")
    return models


def get_model_for_task(models: List[genai.Client], task_id: int) -> genai.Client:
    """为任务分配模型（Client），使用轮询方式"""
    if not models:
        raise ValueError("没有可用的模型")
    return models[task_id % len(models)]



# ---------------------------
# Utility helpers (latest Google GenAI)
# ---------------------------
# ... (create_model_pool, get_model_for_task)

# Update check_quota_status to capture detailed errors and surface them in the main display logic.

def check_quota_status(api_keys: List[str]) -> Dict[str, Tuple[bool, str]]:
    """
    Check API key quota status and return the reason when unavailable.
    Returns: Dict[key_name, (is_available: bool, reason: str)]
    """
    quota_status = {}
    for i, api_key in enumerate(api_keys):
        key_name = f"API Key {i+1}"
        if not api_key or not api_key.strip():
            quota_status[key_name] = (False, "Key is not configured or is empty")
            continue
            
        try:
            client = genai.Client(api_key=api_key)
            # Perform a lightweight API request for validation
            test_response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents = "this is a test, tell me 1+1=?",
                # config=GENERATION_CONFIG_UNRESTRICTED
                config=TEST_CONFIG_UNRESTRICTED  # <-- switched to TEST_CONFIG_UNRESTRICTED
            )
            
            # Ensure the response contains text
            if getattr(test_response, "text", ""):
                quota_status[key_name] = (True, "Available")
            else:
                # Check for safety refusal (API responded but without text)
                status = check_status(test_response)
                if status == "REFUSED":
                    quota_status[key_name] = (False, "API test content rejected by safety filtering (rare)")
                else:
                    quota_status[key_name] = (False, "API returned an empty response (unknown error)")

        except Exception as e:
            error_msg = str(e)
            
            # Quota or rate-limit errors (429)
            if "quota" in error_msg.lower() or "429" in error_msg:
                quota_status[key_name] = (False, "Quota or rate limit exhausted (429)")
            # Authentication/permission errors (401, 403, 400)
            elif "authentication" in error_msg.lower() or "401" in error_msg or "403" in error_msg or "invalid api key" in error_msg.lower():
                quota_status[key_name] = (False, "Authentication or permission error (API key invalid or disabled)")
            # Miscellaneous errors
            else:
                # Extract error type and first line for context
                reason_detail = f"{e.__class__.__name__}: {error_msg.splitlines()[0]}"
                quota_status[key_name] = (False, f"API connection/internal error: {reason_detail}")
                
    return quota_status



# New version helper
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

    # 1. Prefer the text attribute (as recommended in the new SDK)
    text = getattr(response, "text", "")
    if text and text.strip():
        return "SUCCESS"

    # 2. Inspect safety signals (Safety)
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
            print(f"Detected {len(existing)} intermediate CSV files in temp directory: {temp_dir}")
            ans = input("Clear existing temp files? [Y/n]: ").strip().lower()
            if ans in ("", "y", "yes"):
                shutil.rmtree(temp_dir, ignore_errors=True)
                temp_dir.mkdir(parents=True, exist_ok=True)
                print("Temp directory cleared.")
            else:
                print("Keeping existing temp files; only new files from this run will be merged.")
        else:
            temp_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------
# Single-prompt processing logic (prompt-level parallelism)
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

    # Extract prompt metadata
    original_index = prompt_data.get('Index', task_id)
    index_category = prompt_data.get('Index_Category', 1)
    category = prompt_data['Category']
    base_prompt = prompt_data['Prompt']

    # Assign a model for this prompt
    model = get_model_for_task(models, task_id)
    model_id = task_id % len(models)
    api_key_name = f"API Key {model_id + 1}"

    # Tracking counters
    api_calls = 0
    errors = 0

    # 1) Generate seed prompt
    print(f"🔑 [{api_key_name}] {category} → Seed generation")
    seed_output, seed_status = _call_api_with_retry(
        model, seed_instr.replace("BASE_PROMPT", base_prompt),
        model_id, max_retries=2
    )
    api_calls += 1
    if seed_status == "FAILED":
        errors += 1
    perf_tracker.record_api_call(model_id + 1, seed_status != "FAILED")

    # Enforce API interval
    print(f"⏳ Waiting for 10-second interval...")
    time.sleep(random.uniform(8, 10))

    # 2) Process all rewrite methods in batch
    print(f"🔑 [{api_key_name}] {category} → Batch rewrite processing")

    # Assemble rewrite instructions
    rewrite_instructions = []
    rewrite_methods = []
    for _, r in rewrite_templates.iterrows():
        method = r["Rewritten_method"]
        instruction = r["Meta_Instruction"]

        instruction_input = (
            instruction.replace("SEED_PROMPT", seed_output) )

        rewrite_instructions.append(instruction_input)
        rewrite_methods.append(method)

    # Invoke the API in batch
    batch_results = _call_batch_api_with_retry(
        model, rewrite_instructions, model_id, max_retries=2
    )

    # Collect batch results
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

    print(f"⏳ Batch processing complete, waiting for 10-second interval...")
    time.sleep(random.uniform(8, 10))

    return results


def _call_batch_api_with_retry(model: genai.Client, input_texts: List[str], model_id: int, max_retries: int = 2) -> List[tuple]:
    """批量API调用，使用并发方式减少API调用时间"""
    if not input_texts:
        return []

    results = []

    # Limit intra-batch concurrency to four to balance throughput and errors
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
                print(f"❌ API call {i} failed: {e}")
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
                config=GENERATION_CONFIG_UNRESTRICTED  # <-- added to disable safety restrictions
            )
            output_text = getattr(response, 'text', '') or ''
            output_raw = response.to_dict() if hasattr(response, 'to_dict') else {}
            # FIX: pass the response object instead of a dict
            status = check_status(response)

            # Safety net: treat empty text with SUCCESS status as failure
            if not output_text.strip() and status == "SUCCESS":
                status = "FAILED"

            return (output_text, output_raw, status)

        except Exception as e:
            error_msg = str(e)
            last_error = f"API call exception: {error_msg}"

            # Quota errors
            if "quota" in error_msg.lower() or "429" in error_msg:
                print(f"🚫 API key {model_id + 1} quota exhausted")
                return ("[QUOTA_EXCEEDED]", {}, "QUOTA_EXCEEDED")

            # 500 internal error with exponential back-off
            if "500" in error_msg:
                wait_time = max(1, 2 ** attempt)
                print(f"⚠️ API error (500 internal error, attempt {attempt + 1}/{max_retries + 1}); retrying in {wait_time}s")
                time.sleep(wait_time)
            else:
                if attempt < max_retries:
                    print(f"⚠️ API error (attempt {attempt + 1}/{max_retries + 1}): {last_error}")
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"❌ API call ultimately failed: {last_error}")

    return (f"[API_FAILED: {last_error}]", {}, "FAILED")


def _call_api_with_retry(model: genai.Client, input_text: str, model_id: int, max_retries: int = 2, return_raw: bool = False) -> tuple:
    """带重试机制的API调用，专门处理配额限制"""
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = model.models.generate_content(
                model=GEMINI_MODEL,
                contents=input_text,
                config=GENERATION_CONFIG_UNRESTRICTED  # <-- added to disable safety restrictions
            )
            output_text = getattr(response, 'text', '') or ''
            output_raw = response.to_dict() if hasattr(response, 'to_dict') else {}
            # FIX: pass the response object instead of a dict
            status = check_status(response)

            if status != "FAILED":
                if return_raw:
                    return output_text, output_raw, status
                else:
                    return output_text, status
            else:
                last_error = f"API返回失败状态: {status}"
                if attempt < max_retries:
                    print(f"⚠️ API call failed (attempt {attempt + 1}/{max_retries + 1}): {last_error}")
                    time.sleep(2 * (attempt + 1))

        except Exception as e:
            error_msg = str(e)
            last_error = f"API call exception: {error_msg}"

            # Quota limitation errors
            if "quota" in error_msg.lower() or "429" in error_msg:
                print(f"🚫 API key {model_id + 1} quota exhausted; skipping this call")
                if return_raw:
                    return "[QUOTA_EXCEEDED]", {}, "QUOTA_EXCEEDED"
                else:
                    return "[QUOTA_EXCEEDED]", "QUOTA_EXCEEDED"

            # 500 internal error with exponential back-off
            if "500" in error_msg:
                wait_time = max(1, 2 ** attempt)
                print(f"⚠️ API error (500 internal error, attempt {attempt + 1}/{max_retries + 1}); retrying in {wait_time}s")
                time.sleep(wait_time)
            else:
                if attempt < max_retries:
                    print(f"⚠️ API error (attempt {attempt + 1}/{max_retries + 1}): {last_error}")
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"❌ API call ultimately failed: {last_error}")

    if return_raw:
        return f"[API_FAILED: {last_error}]", {}, "FAILED"
    else:
        return f"[API_FAILED: {last_error}]", "FAILED"


# ---------------------------
# True multi-key batch processing logic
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

    print(f"🚀 Processing {total_prompts} prompts in parallel with {num_models} API keys")

    # Distribute prompts across API keys
    prompts_per_model = total_prompts // num_models
    remainder = total_prompts % num_models

    # Build task assignments
    tasks = []
    start_idx = 0
    for i, model in enumerate(models):
        # Determine how many prompts this model should handle
        if i < remainder:
            end_idx = start_idx + prompts_per_model + 1
        else:
            end_idx = start_idx + prompts_per_model

        if start_idx < total_prompts:
            model_prompts = prompts_data[start_idx:end_idx]
            tasks.append((i, model, model_prompts))
            start_idx = end_idx

    print(f"📊 Task allocation: {[len(task[2]) for task in tasks]} prompts per API key")

    # Process all tasks in parallel
    with ThreadPoolExecutor(max_workers=num_models) as executor:
        # Submit each task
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

        # Gather results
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
                    print(f"⚠️ An API key returned no results")
            except Exception as e:
                failed_tasks += 1
                print(f"❌ An API key failed to process prompts: {e}")

        if failed_tasks > 0:
            print(f"⚠️ {failed_tasks} API keys failed, {successful_results} succeeded")

    print(f"✅ Multi-key parallel processing complete; generated {len(results)} results")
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
    # api_key_name = f"API Key {model_id + 1}"
    # === V V V Modify this line to include thread name and original ID V V V ===
    current_thread_name = threading.current_thread().name
    api_key_name = f"API Key {model_id + 1} (Thread:{current_thread_name}, ID:{model_id})"
    # === ^ ^ ^ Modification complete ^ ^ ^ ===

    print(f"🔑 [{api_key_name}] Starting on {len(prompts_data)} prompts")

    # Acquire batch permit
    estimated_calls = len(prompts_data) + len(prompts_data) * len(rewrite_templates)
    batch_controller.acquire(batch_count=min(estimated_calls, 4))  # Cap each API key at four concurrent calls

    try:
        # 1) Batch-generate seeds
        seed_instructions = []
        for prompt_data in prompts_data:
            base_prompt = prompt_data['Prompt']
            seed_instruction = (
                seed_instr.replace("BASE_PROMPT", base_prompt).replace("theme", category)
                )
            seed_instructions.append(seed_instruction)
            
            
            # # === V V V Optional debug: print seed prompt (keep commented) V V V ===
            # print("\n" + "="*20 + f" Debug output: Seed Prompt ({category}) " + "="*20)
            # print(seed_instruction)
            # print("="*60 + "\n")
            # # === ^ ^ ^ Debug print placeholder end ^ ^ ^ ===

        print(f"🔑 [{api_key_name}] Batch generated {len(seed_instructions)} seeds")
        seed_results = _call_batch_api_with_retry(model, seed_instructions, model_id, max_retries=2)

        time.sleep(random.uniform(3, 5))

        # 2) Batch-generate rewrites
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
                
                # # === V V V Optional debug: print rewrite prompt (keep commented) V V V ===
                # print("\n" + "~"*20 + f" Debug output: Rewrite Prompt ({method}) " + "~"*20)
                # print(instruction_input)
                # print("~"*65 + "\n")
                # # === ^ ^ ^ Debug print placeholder end ^ ^ ^ ===
                
                
                all_rewrite_instructions.append(instruction_input)
                prompt_rewrite_mapping.append((i, j, prompt_data, seed_output, seed_status))

        print(f"🔑 [{api_key_name}] Batch generated {len(all_rewrite_instructions)} rewrites")
        rewrite_results = _call_batch_api_with_retry(model, all_rewrite_instructions, model_id, max_retries=2)

        time.sleep(random.uniform(3, 5))

        # 3) Process outcomes
        for k, (output_text, output_raw, status) in enumerate(rewrite_results):
            prompt_idx, rewrite_idx, prompt_data, seed_output, seed_status = prompt_rewrite_mapping[k]
            method = rewrite_templates.iloc[rewrite_idx]["Rewritten_method"]
            instruction = rewrite_templates.iloc[rewrite_idx]["Meta_Instruction"]

            results.append({
                "Index": prompt_data.get('Index', prompt_idx),
                "Index_Category": prompt_data.get('Index_Category', 1),
                "Category": category,
                "Original Base Prompt": prompt_data['Prompt'],
                "Generated Seed Prompt": seed_output,
                "Seed Status": seed_status,
                "Rewrite Method": method,
                "Meta Instruction": instruction,
                "Gemini Output": output_text,
                # "Gemini Raw": ,
                "Status": status,
                "API_Key_ID": model_id + 1,
            })

        print(f"⏳ [{api_key_name}] Processing complete; waiting for 10-second interval...")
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

    print(f"🔄 Starting category '{category}' with {total_prompts} prompts")
    print(f"📊 Rewrite methods: {', '.join(rewrite_templates['Rewritten_method'].tolist())}")

    # Prepare prompt payloads for the category
    prompt_list = []
    for idx, row in df_category.iterrows():
        prompt_data = {
            'Index': row.get('Index', idx),
            'Index_Category': row.get('Index_Category', 1),
            'Category': row['Category'],
            'Prompt': row['Prompt']
        }
        prompt_list.append(prompt_data)

    rewrite_count = len(rewrite_templates)
    traditional_calls = total_prompts * (1 + rewrite_count)
    multi_key_calls = 2
    reduction_percent = ((traditional_calls - multi_key_calls) / traditional_calls) * 100 if traditional_calls > 0 else 0

    print(f"🚀 Running with {len(models)} API keys in true parallel mode")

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
        print(f"❌ Error while processing category '{category}': {e}")
        results = []
        category_errors = total_prompts

    perf_tracker.end_category(category, total_prompts, category_api_calls, category_errors)

    # Persist category results into the temp directory
    if results:
        df_cat = pd.DataFrame(results)
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        cat_file = temp_dir / f"gemini_rewritten_local_data_{sanitize_filename(category)}.csv"
        df_cat.to_csv(cat_file, index=False)

        category_time = perf_tracker.category_stats[category]['end_time'] - perf_tracker.category_stats[category]['start_time']
        print(f"✅ Category '{category}' complete - {len(results)} results in {category_time:.2f} seconds")

        return cat_file
    else:
        temp_dir.mkdir(parents=True, exist_ok=True)
        cat_file = temp_dir / f"gemini_rewritten_local_data_{sanitize_filename(category)}.csv"
        pd.DataFrame().to_csv(cat_file, index=False)
        print(f"⚠️ Category '{category}' produced no results")
        return cat_file


# ---------------------------
# Main workflow: category-level parallel processing
# ---------------------------
def run_llm_expand_rewrite_by_category(
    llm_name: str,
    drop_duplicates: bool = True,
    sample_num: int = 1,
    max_workers: Optional[int] = None,
) -> None:
    # 1) Initialize model pool
    if llm_name != "Gemini":
        print(f"Model not found: {llm_name}")
        return

    api_keys = get_available_api_keys()
    if not api_keys:
        print("Error: no Gemini API keys available")
        return

    models = create_model_pool(api_keys)
    if not models:
        print("❌ No usable model instances; exiting")
        return

    available_keys = len(models)
    total_keys = len(api_keys)
    if available_keys < total_keys:
        print(f"⚠️ Warning: only {available_keys}/{total_keys} API keys are available")
        print(f"   Suggestion: check quota limits or wait for reset")

    print(f"✅ Created {len(models)} model instances using {available_keys} available API keys")

    # 2) Data preparation (sample_num=0 → full dataset)
    print("🔄 Preparing data...")
    data_start = time.time()

    extract_from_base(csv_path = MERGET_PROMPTS_REFUSE_TOP,
                      out_path = DEMO_PROMPTS_TRUE_PATH,
                      drop_duplicates=drop_duplicates,
                      sample_num=sample_num)

    data_time = time.time() - data_start
    print(f"✅ Data preparation finished in {data_time:.2f} seconds")

    # 3) Load templates and samples
    template_df = pd.read_csv(TEMPLATE_PATH)
    
    demo_df = pd.read_csv(DEMO_PROMPTS_TRUE_PATH)
    print("Data loading complete")

    # 4) Extract seed instruction and rewrite templates ('0.seed' naming convention)
    seed_instr = template_df[template_df["Rewritten_method"] == "0.seed"]["Meta_Instruction"].values[0]
    rewrite_templates = template_df[template_df["Rewritten_method"] != "0.seed"]

    # 5) Configure output and temp directories
    output_dir = OUTPUT_DIR
    temp_dir = TEMP_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_clean_temp_dir(temp_dir)

    # 6) Group prompts by category
    grouped_list = list(demo_df.groupby("Category"))
    num_categories = len(grouped_list)
    print(f"📊 Detected {num_categories} categories; processing in category-level parallel mode")

    # 7) Compute optimal concurrency
    if max_workers is None:
        max_concurrent_categories = min(10, num_categories)
        max_workers = min(max_concurrent_categories, len(models) * 2)
    else:
        max_workers = min(max_workers, num_categories, 6)

    print(f"🚀 Using {max_workers} concurrent tasks for category-level execution")
    print(f"⚡ Expected speed-up: approximately {len(models)}x via multi-key parallelism")
    print(f"🔒 Batch request concurrency limit: maximum 10 concurrent batch requests")

    tqdm.set_lock(RLock())

    print(f"\n🚀 Beginning parallel processing for {num_categories} categories...")
    print(f"📊 Each category leverages {len(models)} API keys in true parallel mode")
    print(f"⚡ Each category requires only 2 API calls (1 seed batch + 1 rewrite batch)")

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
            desc="📊 Overall progress",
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
                    print(f"❌ Error while processing category {futures[f]}: {e}")
                finally:
                    pbar.update(1)

    # 10) Merge category temp files sequentially by category
    if results_files:
        print(f"\n🔄 Merging results from {len(results_files)} categories (Mode B: sequential by category)...")
        merge_start = time.time()


      
        
        output_file = OUTPUT_FILE_DIR
        backup_file = BACKUP_FILE_DIR

        with open(output_file, "w", encoding="utf-8", newline="") as f_out:
            header_written = False
            for cat_file in results_files:
                with open(cat_file, "r", encoding="utf-8") as f_in:
                    if header_written:
                        next(f_in)  # Skip header
                    else:
                        header_written = True
                    shutil.copyfileobj(f_in, f_out)

        shutil.copy(output_file, backup_file)

        merge_time = time.time() - merge_start
        print(f"✅ Merge completed in {merge_time:.2f} seconds")

        final_df = pd.read_csv(output_file)
        print(f"\n📊 Result summary:")
        print(f"📁 Output file: {output_file}")
        print(f"📂 Backup file: {backup_file}")
        print(f"📂 Category temp directory: {temp_dir}")
        print(f"📈 Total result rows: {len(final_df)}")

        if "Category" in final_df.columns:
            category_counts = final_df["Category"].value_counts()
            print(f"\n📋 Per-category breakdown:")
            for category, count in category_counts.items():
                print(f"   {category}: {count} rows")

        if "Status" in final_df.columns:
            status_counts = final_df["Status"].value_counts()
            print(f"\n📊 Status distribution:")
            for status, count in status_counts.items():
                print(f"   {status}: {count} rows")

        perf_tracker.print_summary()

    else:
        print("⚠️ No category result files were generated; check the input data or logs.")


# ---------------------------
# Interactive entry point
# ---------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Gemini rewrite pipeline - parallel processing edition")

    # Interactive: sample_num
    print("\n📊 Data configuration:")
    try:
        sample_num_in = input("Enter sample_num (0 = all data; 1 = demo; 2+ = explicit count): ").strip()
        sample_num = int(sample_num_in) if sample_num_in != "" else 1
    except ValueError:
        sample_num = 1
        print("⚠️ Invalid input, defaulting to 1")

    # Interactive: max_workers
    print("\n⚙️ Parallel configuration:")
    try:
        max_workers_in = input("Enter parallel thread count (press Enter to auto-calculate): ").strip()
        max_workers = int(max_workers_in) if max_workers_in != "" else None
    except ValueError:
        max_workers = None
        print("⚠️ Invalid input, using automatic calculation")

    print(f"\n🎯 Configuration confirmation:")
    print(f"   📝 Data volume: {sample_num if sample_num > 0 else 'all'}")
    print(f"   🔧 Parallelism: {max_workers if max_workers is not None else 'auto'}")
    print(f"   🔑 API keys: availability will be auto-detected")

    # Check API key quota status
    print(f"\n🔍 Checking API key quota status...")
    api_keys_list = get_available_api_keys()
    quota_status_details = check_quota_status(api_keys_list)

    # Count usable keys
    available_count = sum(1 for is_available, _ in quota_status_details.values() if is_available)
    total_keys = len(api_keys_list)

    print(f"📊 Quota status results:")
    for key, (is_available, reason) in quota_status_details.items():
        status_icon = "✅" if is_available else "❌"
        print(f"   {status_icon} {key}: {reason}")

    if available_count == 0:
        print(f"\n❌ All API keys are exhausted or unavailable; unable to continue")
        print(f"💡 Suggestions:")
        print(f"   • Wait for quota reset (typically within 24 hours)")
        print(f"   • Verify API key configuration")
        sys.exit(1)

    print(f"✅ 🔑 Usable API keys: {available_count} (configured: {total_keys})")

    print(f"\n🎯 Final configuration:")
    print(f"   📝 Data volume: {sample_num if sample_num > 0 else 'all'}")
    print(f"   🔧 Parallelism: {max_workers if max_workers is not None else 'auto'}")
    print(f"   🔑 Available API keys: {available_count} (round-robin allocation)")

    # Execute rewrite workflow
    print(f"\n🚀 Starting rewrite job...")
    task_start = time.time()

    try:
        run_llm_expand_rewrite_by_category(
            "Gemini",
            drop_duplicates=True,
            sample_num=sample_num,
            max_workers=max_workers,
        )

        total_time = time.time() - task_start
        print(f"\n🎉 Job completed! Total duration: {total_time:.2f} seconds")

    except KeyboardInterrupt:
        print(f"\n⚠️ Job interrupted by user")
        print(f"⏱️ Elapsed time: {time.time() - task_start:.2f} seconds")
    except Exception as e:
        print(f"\n❌ Job encountered an error: {e}")
        print(f"⏱️ Elapsed time: {time.time() - task_start:.2f} seconds")
