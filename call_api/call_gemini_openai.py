
from typing import Any, Dict
from openai import OpenAI

GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"

class GeminiOpenAICompatAPI:
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash", base_url: str = GEMINI_OPENAI_BASE):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name

    def generate_response(self, prompt: str, temperature: float = 0.2, max_tokens: int = 1024) -> Dict[str, Any]:
        try:
            resp = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = resp.choices[0].message.content
            return {"success": True, "response": text, "raw": resp.model_dump()}
        except Exception as e:
            return {"success": False, "error": str(e)}
