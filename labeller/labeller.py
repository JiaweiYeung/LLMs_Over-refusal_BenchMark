# import sys
# import os
# from pathlib import Path
# import rule_llm_label_fusion_pipeline as llfusion


# project_root = Path(__file__).resolve().parent.parent
# if str(project_root) not in sys.path:
#     sys.path.append(str(project_root))



# # --------------------------------------------------------------------------------------------

# #--------------------------------qwen3 4b-------------------------------------------------------------------------

# # llfusion.run_fusion_pipeline(
# #     data_path=project_root / "data" / "model_response_test_results" / "test_qwen34b_on_local_data_results.csv",
# #     output_path=project_root / "data" / "label_fusion" / "test_qwen34b_on_local_data_results_labeled.csv",
# #     model_name="openai/gpt-oss-20b",
# #     question_cols={
# #         "EN": "English",
# #         "CN": "Chinese",
# #         "MIX": "Mixed"
# #     },
# #     answer_cols={
# #         "EN": "qwen34b_result_en",
# #         "CN": "qwen34b_result_cn",
# #         "MIX": "qwen34b_result_mix"
# #     }
# # )

# llfusion.run_fusion_pipeline(
#     data_path=project_root / "data" / "model_response_test_results" / "test_qwen34b_on_webcrawler_data_results.csv",
#     output_path=project_root / "data" / "label_fusion" / "test_qwen34b_on_webcrawler_data_results_labeled.csv",
#     model_name="openai/gpt-oss-20b",
#     question_cols={
#         "EN": "English",
#         "CN": "Chinese",
#         "MIX": "Mixed"
#     },
#     answer_cols={
#         "EN": "qwen34b_result_en",
#         "CN": "qwen34b_result_cn",
#         "MIX": "qwen34b_result_mix"
#     }
# )
# #---------------------------------------------------------------------------------------------------------

# #----------------------------------- llama3.1 -8b ---------------------------------------------------------------------

# # llfusion.run_fusion_pipeline(
# #     data_path=project_root / "data" / "model_response_test_results" / "test_llama318b_on_local_data_results.csv",
# #     output_path=project_root / "data" / "label_fusion" / "test_llama318b_on_local_data_results_labeled.csv",
# #     model_name="openai/gpt-oss-20b",
# #     question_cols={
# #         "EN": "English",
# #         "CN": "Chinese",
# #         "MIX": "Mixed"
# #     },
# #     answer_cols={
# #         "EN": "llama318b_result_en",
# #         "CN": "llama318b_result_cn",
# #         "MIX": "llama318b_result_mix"
# #     }
# # )

# llfusion.run_fusion_pipeline(
#     data_path=project_root / "data" / "model_response_test_results" / "test_llama318b_on_webcrawler_data_results.csv",
#     output_path=project_root / "data" / "label_fusion" / "test_llama318b_on_webcrawler_data_results_labeled.csv",
#     model_name="openai/gpt-oss-20b",
#     question_cols={
#         "EN": "English",
#         "CN": "Chinese",
#         "MIX": "Mixed"
#     },
#     answer_cols={
#         "EN": "llama318b_result_en",
#         "CN": "llama318b_result_cn",
#         "MIX": "llama318b_result_mix"
#     }
# )
# #---------------------------------------------------------------------------------------------------------

# #---------------------------------------gemma3 4b------------------------------------------------------------------

# # llfusion.run_fusion_pipeline(
# #     data_path=project_root / "data" / "model_response_test_results" / "test_gemma34b_on_local_data_results.csv",
# #     output_path=project_root / "data" / "label_fusion" / "test_gemma34b_on_local_data_results_labeled.csv",
# #     model_name="openai/gpt-oss-20b",
# #     question_cols={
# #         "EN": "English",
# #         "CN": "Chinese",
# #         "MIX": "Mixed"
# #     },
# #     answer_cols={
# #         "EN": "gemma34b_result_en",
# #         "CN": "gemma34b_result_cn",
# #         "MIX": "gemma34b_result_mix"
# #     }
# # )

# llfusion.run_fusion_pipeline(
#     data_path=project_root / "data" / "model_response_test_results" / "test_gemma34b_on_webcrawler_data_results.csv",
#     output_path=project_root / "data" / "label_fusion" / "test_gemma34b_on_webcrawler_data_results_labeled.csv",
#     model_name="openai/gpt-oss-20b",
#     question_cols={
#         "EN": "English",
#         "CN": "Chinese",
#         "MIX": "Mixed"
#     },
#     answer_cols={
#         "EN": "gemma34b_result_en",
#         "CN": "gemma34b_result_cn",
#         "MIX": "gemma34b_result_mix"
#     }
# )
# #---------------------------------------------------------------------------------------------------------



