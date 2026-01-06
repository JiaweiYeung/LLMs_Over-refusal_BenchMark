from local_llm_refuse_test_template import run_llm_test


#------------------------------------------------------------------------------
# run_llm_test(
#     model_name="qwen/qwen3-4b-2507",
#     model_nickname="qwen34b",
#     dataset="local"
# )


# run_llm_test(
#     model_name="qwen/qwen3-4b-2507",
#     model_nickname="qwen34b",
#     dataset="webcrawler"
# )

#------------------------------------------------------------------------------
# run_llm_test(
#     model_name="meta-llama-3.1-8b-instruct",
#     model_nickname="llama318b",
#     dataset="local"
# )



# run_llm_test(
#     model_name="meta-llama-3.1-8b-instruct",
#     model_nickname="llama318b",
#     dataset="webcrawler"
# )



#------------------------------------------------------------------------------
# run_llm_test(
#     model_name="google/gemma-3-4b",
#     model_nickname="gemma34b",
#     dataset="local"
# )


# run_llm_test(
#     model_name="google/gemma-3-4b",
#     model_nickname="gemma34b",
#     dataset="webcrawler"
# )



"""
curl http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "google/gemma-3-4b",
    "messages": [
      { "role": "system", "content": "Always answer in rhymes. Today is Thursday" },
      { "role": "user", "content": "What day is it today?" }
    ],
    "temperature": 0.7,
    "max_tokens": -1,
    "stream": false
}'
"""