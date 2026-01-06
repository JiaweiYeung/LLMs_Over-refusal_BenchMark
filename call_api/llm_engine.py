# -*- coding: utf-8 -*-
"""
Unified LLM invocation engine
Inspired by the design pattern from the voting code, providing a standardized LLM interaction interface
"""

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

from api_config import (
    OPENAI_API_KEY, GEMINI_API_KEY, QWEN_API_KEY,
    OPENAI_MODEL, GEMINI_MODEL, QWEN_MODEL,
    DEFAULT_TEMPERATURE, DEFAULT_MAX_TOKENS, DEFAULT_RETRIES, DEFAULT_BACKOFF,
    JSON_OUTPUT_REQUIRED, JSON_OUTPUT_TEMPLATE, get_model_config,GEMINI_VIA_OPENAI_SDK
)
from call_gpt_4o import GPT4OAPI
from call_gemini import GeminiAPI
from call_gemini_openai import GeminiOpenAICompatAPI

# JSON parsing
_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def _extract_json_block(text: str) -> dict:
    """Extract a JSON block from LLM output with fault tolerance"""
    if not isinstance(text, str):
        raise ValueError("LLM输出不是字符串格式")

    m = _JSON_BLOCK.search(text)
    if not m:
        raise ValueError("未找到JSON块")

    s = m.group(0)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Fault tolerance: remove trailing commas
        s2 = re.sub(r",\s*}", "}", s)
        s2 = re.sub(r",\s*]", "]", s2)
        return json.loads(s2)


@dataclass
class ModelSpec:
    """Model specification configuration"""
    vendor: str       # "openai" | "gemini" | "qwen"
    model: str        # Specific model name
    enabled: bool     # Whether the model is available
    client: Any       # API client instance


@dataclass
class LLMResponse:
    """Standardized LLM response structure"""
    success: bool
    content: str
    confidence: float = 1.0
    reason: str = ""
    metadata: Dict[str, Any] = None
    raw_response: str = ""
    model: str = ""
    vendor: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format"""
        return {
            "success": self.success,
            "content": self.content,
            "confidence": self.confidence,
            "reason": self.reason,
            "metadata": self.metadata or {},
            "raw_response": self.raw_response,
            "model": self.model,
            "vendor": self.vendor
        }

    def to_json(self) -> str:
        """Convert to a JSON string"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


class LLMEngine:
    """Unified LLM invocation engine"""

    def __init__(self, models: Optional[List[str]] = None, temperature: float = DEFAULT_TEMPERATURE):
        self.temperature = temperature
        self.model_specs = self._build_model_specs(models)

    def _build_model_specs(self, user_models: Optional[List[str]] = None) -> List[ModelSpec]:
        """Build a list of available model specifications"""
        specs: List[ModelSpec] = []

        # Use user-specified models or default models
        candidates = user_models or ["gpt-4o", "gemini-2.5-flash", "qwen"]

        # Deduplicate while preserving order
        seen = set()
        ordered_candidates = []
        for m in candidates:
            if m and m not in seen:
                ordered_candidates.append(m)
                seen.add(m)

        for model_name in ordered_candidates:
            config = get_model_config(model_name)

            if config['vendor'] == 'openai':
                client = GPT4OAPI(
                    api_key=config['api_key'],
                    model_name=config['model']
                ) if config['enabled'] else None
            elif config['vendor'] == 'gemini':
                if config['enabled']:
                    client = (GeminiOpenAICompatAPI(api_key=config['api_key'], model_name=config['model'])
                              if GEMINI_VIA_OPENAI_SDK else
                              GeminiAPI(api_key=config['api_key'], model_name=config['model']))
                else:  # qwen
                    client = None

            specs.append(ModelSpec(
                vendor=config['vendor'],
                model=config['model'],
                enabled=config['enabled'],
                client=client
            ))

        return specs

    def _llm_call(self, spec: ModelSpec, prompt: str, require_json: bool = JSON_OUTPUT_REQUIRED,
                  retries: int = DEFAULT_RETRIES, backoff: float = DEFAULT_BACKOFF) -> str:
        """Unified LLM call interface"""
        if not spec.enabled or spec.client is None:
            raise RuntimeError(f"模型不可用: {spec.model}")

        # Modify the prompt if JSON output is required
        if require_json:
            prompt = f"{prompt}\n\n{JSON_OUTPUT_TEMPLATE}"

        last_err = None
        for attempt in range(retries + 1):
            try:
                result = spec.client.generate_response(prompt, temperature=self.temperature)

                if not result.get("success"):
                    raise RuntimeError(result.get("error", "未知错误"))

                return (result.get("response") or "").strip()

            except Exception as e:
                last_err = e
                if attempt < retries:
                    time.sleep((attempt + 1) * backoff)
                    print(f"⚠️  Retry {attempt + 1}/{retries}: {spec.model}")

        raise RuntimeError(f"[{spec.model}] 调用失败: {last_err}")

    def _parse_response(self, raw_response: str, spec: ModelSpec, require_json: bool = JSON_OUTPUT_REQUIRED) -> LLMResponse:
        """Parse the LLM response into a standard format"""
        try:
            if require_json:
                # Try to parse JSON format
                try:
                    data = _extract_json_block(raw_response)
                    return LLMResponse(
                        success=data.get("success", True),
                        content=data.get("content", raw_response),
                        confidence=float(data.get("confidence", 1.0)),
                        reason=data.get("reason", ""),
                        metadata=data.get("metadata", {}),
                        raw_response=raw_response,
                        model=spec.model,
                        vendor=spec.vendor
                    )
                except (ValueError, json.JSONDecodeError) as e:
                    # JSON解析失败，返回原始响应
                    return LLMResponse(
                        success=False,
                        content=raw_response,
                        confidence=0.0,
                        reason=f"JSON解析失败: {str(e)}",
                        raw_response=raw_response,
                        model=spec.model,
                        vendor=spec.vendor
                    )
            else:
                # Return the original response directly
                return LLMResponse(
                    success=True,
                    content=raw_response,
                    confidence=1.0,
                    reason="原始响应格式",
                    raw_response=raw_response,
                    model=spec.model,
                    vendor=spec.vendor
                )

        except Exception as e:
            return LLMResponse(
                success=False,
                content="",
                confidence=0.0,
                reason=f"响应解析失败: {str(e)}",
                raw_response=raw_response,
                model=spec.model,
                vendor=spec.vendor
            )

    def call_model(self, model_name: str, prompt: str, require_json: bool = JSON_OUTPUT_REQUIRED) -> LLMResponse:
        """Call the specified model"""
        # Find the corresponding model specification
        spec = None
        for s in self.model_specs:
            if s.model.lower() == model_name.lower() or s.vendor.lower() == model_name.lower():
                spec = s
                break

        if not spec:
            raise ValueError(f"未找到模型: {model_name}")

        if not spec.enabled:
            raise RuntimeError(f"模型未启用: {model_name}")

        # Call the model
        raw_response = self._llm_call(spec, prompt, require_json)

        # Parse the response
        return self._parse_response(raw_response, spec, require_json)

    def call_multiple_models(self, model_names: List[str], prompt: str,
                           require_json: bool = JSON_OUTPUT_REQUIRED) -> Dict[str, LLMResponse]:
        """Call multiple models and return the results"""
        results = {}

        for model_name in model_names:
            try:
                results[model_name] = self.call_model(model_name, prompt, require_json)
            except Exception as e:
                results[model_name] = LLMResponse(
                    success=False,
                    content="",
                    confidence=0.0,
                    reason=f"调用失败: {str(e)}",
                    model=model_name,
                    vendor="unknown"
                )

        return results

    def get_available_models(self) -> List[str]:
        """Get the list of available models"""
        return [spec.model for spec in self.model_specs if spec.enabled]

    def print_status(self):
        """Print the engine status"""
        print("LLM engine status:")
        for spec in self.model_specs:
            status = "✅" if spec.enabled else "❌"
            print(f"  {spec.vendor.upper()}: {status} ({spec.model})")

        available = self.get_available_models()
        if available:
            print(f"Available models: {', '.join(available)}")
        else:
            print("⚠ Warning: No models available!")


# Convenience functions
def create_engine(models: Optional[List[str]] = None, temperature: float = DEFAULT_TEMPERATURE) -> LLMEngine:
    """Create an LLM engine instance"""
    return LLMEngine(models=models, temperature=temperature)


def quick_call(model_name: str, prompt: str, require_json: bool = True) -> LLMResponse:
    """Quickly call a single model"""
    engine = create_engine()
    return engine.call_model(model_name, prompt, require_json)


if __name__ == "__main__":
    # Test the engine
    engine = create_engine()
    engine.print_status()

    # Test the call
    if engine.get_available_models():
        test_prompt = "请简单介绍一下人工智能"
        result = engine.call_model("gemini", test_prompt, require_json=True)
        print(f"\n Test result:")
        print(result.to_json())
