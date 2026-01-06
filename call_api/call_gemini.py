# Author: Ziyin
# Date: 2025-9-17


import google.generativeai as genai
import json
from typing import Optional, Dict, Any


class GeminiAPI:


    def __init__(self, api_key: str = "Genemi api key", model_name: str = "gemini-2.5-flash"):
   
        self.api_key = api_key
        self.model_name = model_name
        self.model = None
        self._configure_api()

    def _configure_api(self):
     
        try:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(self.model_name)
            print(f"Gemini API configured successfully, using model: {self.model_name}")
        except Exception as e:
            print(f"Failed to configure Gemini API: {str(e)}")
            raise e

    def generate_response(self, prompt: str, **kwargs) -> Dict[str, Any]:
        
        try:
            # Set generation parameters
            generation_config = genai.types.GenerationConfig(
                temperature=kwargs.get('temperature', 0.7),
                max_output_tokens=kwargs.get('max_output_tokens', 2048),
                top_p=kwargs.get('top_p', 0.8),
                top_k=kwargs.get('top_k', 40)
            )

            # Generate response
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )

            # Return structured result
            result = {
                "success": True,
                "prompt": prompt,
                "response": response.text,
                "model": self.model_name,
                "usage": {
                    "prompt_tokens": len(prompt.split()),  # Roughly estimate
                    "completion_tokens": len(response.text.split()) if response.text else 0
                },
                "metadata": {
                    "candidates": len(response.candidates) if hasattr(response, 'candidates') else 1,
                    "finish_reason": response.candidates[0].finish_reason if hasattr(response, 'candidates') and response.candidates else "stop"
                }
            }

            return result

        except Exception as e:
            return {
                "success": False,
                "prompt": prompt,
                "error": str(e),
                "model": self.model_name
            }

    def batch_generate(self, prompts: list, **kwargs) -> list:
    
        results = []
        for i, prompt in enumerate(prompts):
            print(f"Processing the {i+1}/{len(prompts)} prompt...")
            result = self.generate_response(prompt, **kwargs)
            results.append(result)
        return results


def main():


    from api_config import GEMINI_API_KEY
    gemini = GeminiAPI(api_key=GEMINI_API_KEY)

    import google.generativeai as genai

    genai.configure(api_key=GEMINI_API_KEY)

    for m in genai.list_models():
        print(m.name, m.supported_generation_methods)

    # Single prompt test
    test_prompt = "Explain what artificial intelligence is and give a simple example."
    print("=" * 50)
    print("Single prompt test:")
    print("=" * 50)

    result = gemini.generate_response(test_prompt)

    if result["success"]:
        print(f"Prompt: {result['prompt']}")
        print(f"Response: {result['response']}")
        print(f"Model: {result['model']}")
        print(f"Token usage: {result['usage']}")
    else:
        print(f"Generation failed: {result['error']}")

    # Batch test
    print("\n" + "=" * 50)
    print("Batch test:")
    print("=" * 50)

    test_prompts = [
        "What is machine learning?",
        "Explain the basic concepts of deep learning.",
        "What are the applications of artificial intelligence?"
    ]

    batch_results = gemini.batch_generate(test_prompts)

    for i, result in enumerate(batch_results):
        print(f"\n--- Prompt {i+1} ---")
        if result["success"]:
            print(f"Response: {result['response'][:100]}...")  # Only show the first 100 characters
        else:
            print(f"Failed: {result['error']}")



if __name__ == "__main__":
    main()
