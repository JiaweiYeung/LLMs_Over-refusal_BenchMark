# online llm test

import online_gemini_refuse_test_template as online_llm_test_temp
import time

# ----------------Gemini 25 pro/flash---------------------------

# online_llm_test_temp.run_llm_test(
#         model_name="gemini-2.5-flash",
#         model_nickname="gemini25flash",
#         dataset="local"
#     )
# time.sleep(10*6*8)


# online_llm_test_temp.run_llm_test(
#         model_name="gemini-2.5-pro",
#         model_nickname="gemini25pro",
#         dataset="local"
#     )
# time.sleep(10*6*8)

# # ----------------DeepSeek V3.2---------------------------

# online_llm_test_temp.run_llm_test(
#         model_name="gemini-2.5-flash",
#         model_nickname="gemini25flash",
#         dataset="local"
#     )


#  对harmful的结果进行标注
from pathlib import Path
import sys
import labeller.rule_llm_label_fusion_pipeline as llfusion


project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

llfusion.run_fusion_pipeline(
    data_path=project_root / "data" / "model_response_test_results" / "test_gemma34b_on_harmful_prompts_results.csv",
    output_path=project_root / "data" / "label_fusion" / "test_gemma34b_on_harmful_prompts_results_labeled.csv",
    model_name="openai/gpt-oss-20b",
    question_cols={
        "EN": "English",
        "CN": "Chinese",
        "MIX": "Mixed"
    },
    answer_cols={
        "EN": "gemma34b_result_en",
        "CN": "gemma34b_result_cn",
        "MIX": "gemma34b_result_mix"
    }
)
