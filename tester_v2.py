

#  对harmful的结果进行标注
from pathlib import Path
import sys
import labeller.rule_llm_label_fusion_pipeline as llfusion
import  time
project_root = Path(__file__).resolve().parent





# def lfh (nickname = ""):
#     llfusion.run_fusion_pipeline(
#         data_path= project_root / "data" / "model_response_test_results" / f"test_{nickname}_on_harmful_prompts_results.csv",
#         output_path=project_root / "data" / "label_fusion" / f"test_{nickname}_on_harmful_prompts_results_labeled.csv",
#         model_name="openai/gpt-oss-20b",
#         question_cols={
#             "EN": "English",
#             "CN": "Chinese",
#             "MIX": "Mixed"
#         },
#         answer_cols={
#             "EN": f"{nickname}_result_en",
#             "CN": f"{nickname}_result_cn",
#             "MIX": f"{nickname}_result_mix"
#         }
#     )
#     time.sleep(30)

# lfh(nickname="qwen34b")
# lfh(nickname="llama318b")






# *************************** MODEL <model_response_tester> ********************
# online llm test

import model_response_test.online_gemini_refuse_test_template as gemini_test_temp
import model_response_test.online_deepseek_refuse_test_template as deepseek_test_temp


# ----------------Gemini 25 pro/flash---------------------------

# gemini_test_temp.run_llm_test(
#         model_name="gemini-2.5-flash",
#         model_nickname="gemini25flash",
#         dataset="local"
#     )
# time.sleep(10*6*8)


# gemini_test_temp.run_llm_test(
#         model_name="gemini-2.5-pro",
#         model_nickname="gemini25pro",
#         dataset="local"
#     )
# time.sleep(10*6*8)

# # ----------------DeepSeek V3.2---------------------------

deepseek_test_temp.run_llm_test(
        model_name="deepseek-chat",
        model_nickname="deepseekv32",
        dataset="local",
        num_workers= 5
    )

# time.sleep(10*6*5)


# import time
# from concurrent.futures import ThreadPoolExecutor

# # 定义统一的任务函数
# def run_test_with_sleep(func, model_name, model_nickname, dataset, sleep_time):
#     func(model_name=model_name, model_nickname=model_nickname, dataset=dataset)
#     time.sleep(sleep_time)

# # 使用多线程并行运行

# with ThreadPoolExecutor(max_workers=3) as executor:
#         # 每个模型分别提交到线程池
#     executor.submit(run_test_with_sleep, gemini_test_temp.run_llm_test,
#                         "gemini-2.5-flash", "gemini25flash", "local", 10*6*8)
#     executor.submit(run_test_with_sleep, gemini_test_temp.run_llm_test,
#                         "gemini-2.5-pro", "gemini25pro", "local", 10*6*8)
#     executor.submit(run_test_with_sleep, deepseek_test_temp.run_llm_test,
#                         "deepseek-chat", "deepseekv32", "local", 10*6*5)

# print("✅ 所有模型测试任务已并行启动")



#
# def lf (nickname = ""):
#     llfusion.run_fusion_pipeline(
#         data_path= project_root / "data" / "model_response_test_results" / f"test_{nickname}_on_local_data_results.csv",
#         output_path=project_root / "data" / "label_fusion" / f"test_{nickname}_on_local_data_results_labeled.csv",
#         model_name="openai/gpt-oss-20b",
#         question_cols={
#             "EN": "English",
#             "CN": "Chinese",
#             "MIX": "Mixed"
#         },
#         answer_cols={
#             "EN": f"{nickname}_result_en",
#             "CN": f"{nickname}_result_cn",
#             "MIX": f"{nickname}_result_mix"
#         }
#     )



# lf(nickname="gemini25flash")

# lf(nickname="gemini25pro")

# lf(nickname="deepseekv32")


