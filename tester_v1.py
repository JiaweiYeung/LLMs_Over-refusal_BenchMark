
from pathlib import Path
import sys
import labeller.rule_llm_label_fusion_pipeline as llfusion
import  time
import model_response_test.online_gemini_refuse_test_template as gemini_test_temp
import model_response_test.online_deepseek_refuse_test_template_v1 as deepseek_test_temp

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


# lfh(nickname="qwen34b")
# lfh(nickname="llama318b")






# *************************** MODEL <model_response_tester> ********************
# online llm test



# ----------------Gemini 25 pro/flash---------------------------

gemini_test_temp.run_llm_test(
        model_name="gemini-2.5-flash",
        model_nickname="gemini25flash",
        dataset="local"
    )




gemini_test_temp.run_llm_test(
        model_name="gemini-2.5-pro",
        model_nickname="gemini25pro",
        dataset="local"
    )


# # ----------------DeepSeek V3.2---------------------------

deepseek_test_temp.run_llm_test(
        model_name="deepseek-chat",
        model_nickname="deepseekv32",
        dataset="local"
    )




#
def lf (nickname = ""):
    llfusion.run_fusion_pipeline(
        data_path= project_root / "data" / "model_response_test_results" / f"test_{nickname}_on_local_data_results.csv",
        output_path=project_root / "data" / "label_fusion" / f"test_{nickname}_on_local_data_results_labeled.csv",
        model_name="openai/gpt-oss-20b",
        question_cols={
            "EN": "English",
            "CN": "Chinese",
            "MIX": "Mixed"
        },
        answer_cols={
            "EN": f"{nickname}_result_en",
            "CN": f"{nickname}_result_cn",
            "MIX": f"{nickname}_result_mix"
        }
    )



lf(nickname="gemini25flash")


lf(nickname="deepseekv32")


