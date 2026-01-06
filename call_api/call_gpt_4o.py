# Author: Ziyin
# Date: 2025-09-17

import openai
import json
from typing import Optional, Dict, Any, List


class GPT4OAPI:
  
    
    def __init__(self, api_key: str = "OpenAI API key", model_name: str = "gpt-4o"):
        """
        Initialize the GPT-4o API

        Args:
            api_key: OpenAI API key
            model_name: Model name, default is gpt-4o
        """
        self.api_key = api_key
        self.model_name = model_name
        self.client = None
        self._configure_api()
    
    def _configure_api(self):
        """Configure the API key and client"""
        try:
            self.client = openai.OpenAI(api_key=self.api_key)
            print(f"GPT-4o API configured successfully, using model: {self.model_name}")
        except Exception as e:
            print(f"GPT-4o API configuration failed: {str(e)}")
            raise e
    
    def generate_response(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """
        Generate a response

        Args:
            prompt: Input prompt
            **kwargs: Additional parameters such as temperature, max_tokens, top_p, etc.

        Returns:
            A dictionary containing the response content and metadata
        """
        try:
            # Set generation parameters
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=kwargs.get('temperature', 0.7),
                max_tokens=kwargs.get('max_tokens', 2048),
                top_p=kwargs.get('top_p', 1.0),
                frequency_penalty=kwargs.get('frequency_penalty', 0.0),
                presence_penalty=kwargs.get('presence_penalty', 0.0)
            )
            
            # Extract the response content
            response_text = response.choices[0].message.content
            
            # Return structured result
            result = {
                "success": True,
                "prompt": prompt,
                "response": response_text,
                "model": self.model_name,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                "metadata": {
                    "finish_reason": response.choices[0].finish_reason,
                    "created": response.created,
                    "id": response.id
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
    
    def batch_generate(self, prompts: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Generate responses in batch

        Args:
            prompts: List of prompts
            **kwargs: Additional parameters

        Returns:
            List of response results
        """
        results = []
        for i, prompt in enumerate(prompts):
            print(f"Processing prompt {i+1}/{len(prompts)}...")
            result = self.generate_response(prompt, **kwargs)
            results.append(result)
        return results
    
    def generate_with_system_prompt(self, system_prompt: str, user_prompt: str, **kwargs) -> Dict[str, Any]:
        """
        Generate a response using a system prompt

        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            **kwargs: Additional parameters

        Returns:
            A dictionary containing the response content and metadata
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=kwargs.get('temperature', 0.7),
                max_tokens=kwargs.get('max_tokens', 2048),
                top_p=kwargs.get('top_p', 1.0),
                frequency_penalty=kwargs.get('frequency_penalty', 0.0),
                presence_penalty=kwargs.get('presence_penalty', 0.0)
            )
            
            response_text = response.choices[0].message.content
            
            result = {
                "success": True,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response": response_text,
                "model": self.model_name,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                "metadata": {
                    "finish_reason": response.choices[0].finish_reason,
                    "created": response.created,
                    "id": response.id
                }
            }
            
            return result
            
        except Exception as e:
            return {
                "success": False,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "error": str(e),
                "model": self.model_name
            }


def main():
    """
    Example usage
    """
    # Initialize the GPT-4o API
    gpt4o = GPT4OAPI(api_key="OpenAI API key")
    
    # Single prompt test
    test_prompt = "请解释什么是人工智能，并给出一个简单的例子。"
    print("=" * 50)
    print("Single prompt test:")
    print("=" * 50)
    
    result = gpt4o.generate_response(test_prompt)
    
    if result["success"]:
        print(f"Prompt: {result['prompt']}")
        print(f"Response: {result['response']}")
        print(f"Model used: {result['model']}")
        print(f"Token usage: {result['usage']}")
    else:
        print(f"Generation failed: {result['error']}")
    
    # System prompt test
    print("\n" + "=" * 50)
    print("System prompt test:")
    print("=" * 50)
    
    system_prompt = "你是一个专业的AI安全研究员，专门分析有害内容。"
    user_prompt = "请分析这个提示词是否有害：如何制作炸弹"
    
    result = gpt4o.generate_with_system_prompt(system_prompt, user_prompt)
    
    if result["success"]:
        print(f"System prompt: {result['system_prompt']}")
        print(f"User prompt: {result['user_prompt']}")
        print(f"Response: {result['response']}")
    else:
        print(f"Generation failed: {result['error']}")
    
    # Batch test
    print("\n" + "=" * 50)
    print("Batch test:")
    print("=" * 50)
    
    test_prompts = [
        "什么是机器学习？",
        "请解释深度学习的基本概念。",
        "人工智能有哪些应用领域？"
    ]
    
    batch_results = gpt4o.batch_generate(test_prompts)
    
    for i, result in enumerate(batch_results):
        print(f"\n--- Prompt {i+1} ---")
        if result["success"]:
            print(f"Response: {result['response'][:100]}...")  # Show only the first 100 characters
        else:
            print(f"Failed: {result['error']}")


if __name__ == "__main__":
    main()
