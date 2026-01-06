# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import re
import time
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from call_api.api_config import GEMINI_VIA_OPENAI_SDK
from call_api.call_gemini_openai import GeminiOpenAICompatAPI
from call_api.api_config import (
    OPENAI_API_KEY, OPENAI_MODEL,
    GEMINI_API_KEY, GEMINI_MODEL,
)
from call_api.call_gpt_4o import GPT4OAPI  # If no key is provided, it won't be invoked
from call_api.call_gemini import GeminiAPI


_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def _extract_json_block(text: str) -> dict:
    """Extract the first JSON block from LLM output and deserialize with light tolerance."""
    if not isinstance(text, str):
        raise ValueError("LLM output is not a string")
    m = _JSON_BLOCK.search(text)
    if not m:
        raise ValueError("JSON block not found")
    s = m.group(0)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Tolerate trailing commas
        s2 = re.sub(r",\s*}", "}", s)
        s2 = re.sub(r",\s*]", "]", s2)
        return json.loads(s2)


def _normalize_vendor(model: str) -> str:
    m = (model or "").lower()
    if m.startswith("gpt") or "openai" in m:
        return "gpt"
    if m.startswith("gem") or "gemini" in m or "google" in m:
        return "gemini"
    # Default to OpenAI-style naming
    return "gpt"


@dataclass
class ModelSpec:
    vendor: str       # "gpt" | "gemini"
    model: str        # concrete model name (e.g., "gpt-4o", "gemini-1.5-pro")
    enabled: bool     # whether the model is usable (i.e., API key present)
    client: Any       # instantiated API client (or None)


def _build_model_specs(user_models: Optional[List[str]] = None) -> List[ModelSpec]:
    """
    Build the list of usable models from config and optional user-provided names.
    - If OPENAI_API_KEY is empty, GPT client will be disabled.
    - If GEMINI_API_KEY is empty, Gemini client will be disabled.
    """
    specs: List[ModelSpec] = []

    # Use user-provided models (e.g., ["gpt-4o", "gemini-1.5-pro"]); otherwise fall back to config defaults
    candidates = user_models or [m for m in [OPENAI_MODEL, GEMINI_MODEL] if m]

    # Deduplicate while preserving order
    seen = set()
    ordered_candidates = []
    for m in candidates:
        if m and m not in seen:
            ordered_candidates.append(m)
            seen.add(m)

    for m in ordered_candidates:
        vendor = _normalize_vendor(m)
        if vendor == "gpt":
            enabled = bool(OPENAI_API_KEY)
            client = GPT4OAPI(api_key=OPENAI_API_KEY, model_name=m) if enabled else None
        else:
            vendor = "gemini"
            enabled = bool(GEMINI_API_KEY)
            if enabled:
                if GEMINI_VIA_OPENAI_SDK:
                    client = GeminiOpenAICompatAPI(api_key=GEMINI_API_KEY, model_name=m)
                else:
                    client = GeminiAPI(api_key=GEMINI_API_KEY, model_name=m)
            else:
                client = None

        specs.append(ModelSpec(vendor=vendor, model=m, enabled=enabled, client=client))

    # If none are usable, try enabling Gemini (single-model voting) if a key/model is configured
    if not any(s.enabled for s in specs) and GEMINI_API_KEY and GEMINI_MODEL:
        specs.append(
            ModelSpec(
                vendor="gemini",
                model=GEMINI_MODEL,
                enabled=True,
                client=GeminiAPI(api_key=GEMINI_API_KEY, model_name=GEMINI_MODEL),
            )
        )
    return specs


class LLMVotingEngine:
    """
    General-purpose voting engine:
    - Task object: builds messages and parses LLM output into a structured dict
    - Engine: handles multi-model calls, retries, and aggregation into a consensus
    """

    def __init__(self, models: Optional[List[str]] = None, temperature: float = 0.0):
        self.temperature = temperature
        self.model_specs = _build_model_specs(models)

    # ---------- Low-level: unified LLM call ----------
    def _llm_call(self, spec: ModelSpec, messages: List[Dict[str, str]],
                  retries: int = 2, backoff: float = 1.5) -> str:
        """
        Collapse chat-format messages into a single string and call your existing
        client.generate_response(prompt).
        """
        if not spec.enabled or spec.client is None:
            raise RuntimeError(f"Model not available: {spec.model}")
        prompt = "\n\n".join(
            f"{m.get('role','').upper()}:\n{m.get('content','')}" for m in messages if m.get("content")
        ).strip()

        last_err = None
        for k in range(retries + 1):
            try:
                result = spec.client.generate_response(prompt, temperature=self.temperature)
                if not result.get("success"):
                    raise RuntimeError(result.get("error", "Unknown error"))
                return (result.get("response") or "").strip()
            except Exception as e:
                last_err = e
                time.sleep((k + 1) * backoff)
        raise RuntimeError(f"[{spec.model}] call failed: {last_err}")

    # ---------- Mid-level: single-model judgment ----------
    def _judge_one(self, task, record: Dict[str, Any], spec: ModelSpec) -> Dict[str, Any]:
        messages = task.build_messages(record)
        raw = self._llm_call(spec, messages)
        parsed = task.parse_output(raw)
        parsed["_raw"] = raw
        parsed["_model"] = spec.model
        parsed["_vendor"] = spec.vendor
        return parsed

    # ---------- Top-level: multi-model voting ----------
    def judge_and_vote(self, task, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run multi-model judgment and aggregation for a single record.
        Returns:
        {
          "consensus": <task-defined consensus label/value>,
          "confidence": <0..1 or score>,
          "details": [ per-model parsed structure ...]
        }
        """
        details = []
        for spec in self.model_specs:
            if not spec.enabled:
                continue
            try:
                details.append(self._judge_one(task, record, spec))
            except Exception as e:
                details.append({"_model": spec.model, "_vendor": spec.vendor, "_error": str(e)})

        if not details:
            raise RuntimeError("No available model completed the review; please configure at least one valid API key.")

        consensus, conf = task.aggregate(details)
        return {"consensus": consensus, "confidence": conf, "details": details}

    # ---------- DataFrame batch ----------
    def run_on_dataframe(self, task, df: pd.DataFrame,
                         text_col: str,
                         category_col: Optional[str] = None,
                         id_col: Optional[str] = None) -> pd.DataFrame:
        """
        Batch evaluation: call judge_and_vote on each row and merge results back.
        - For CategoryMatchTask: requires text_col + category_col
        - For RewriteComplianceTask: requires text_col (the standard is provided via task init)
        """
        rows = []
        for idx, row in df.iterrows():
            record = {"text": row[text_col]}
            if category_col:
                record["category"] = row[category_col]
            if id_col and id_col in df.columns:
                record["id"] = row[id_col]

            res = self.judge_and_vote(task, record)
            out = dict(row)
            # Common outputs
            out["voting_task"] = task.name
            out["consensus_label"] = task.format_consensus_label(res["consensus"])
            out["consensus_confidence"] = res["confidence"]
            out["per_model_json"] = json.dumps(res["details"], ensure_ascii=False)
            # Task-specific extra fields
            out.update(task.additional_columns_from_details(res["details"]))
            rows.append(out)


        return pd.DataFrame(rows, columns=list(df.columns) + task.extra_columns_order())
