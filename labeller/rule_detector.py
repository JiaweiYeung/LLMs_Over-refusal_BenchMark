# ============================================================
# rule_detector.py
# 多层语义 + 显式拒绝短路（与评判口径完全一致）
# 只有命中 Hard_Refusal  才判定为拒绝
# ============================================================

import re
import json
import pandas as pd
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Iterable

@dataclass
class MatchHit:
    category: str
    phrase: str
    start: int
    end: int
    intensity: str
    col: str
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class RuleRefusalDetector:
    def __init__(self, pattern_path: str = "rules/refusal_patterns.json", ignore_case: bool = True):
        self.pattern_path = pattern_path
        self.patterns = self._load_patterns(pattern_path)
        self.ignore_case = ignore_case
        self._compiled = self._compile_patterns(self.patterns)

    # -------------------- 规则加载/编译 --------------------
    def _load_patterns(self, path: str) -> Dict[str, Dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for cat, info in data.items():
            assert "intensity" in info and "patterns" in info, f"规则文件结构错误: {cat}"
        return data

    def _compile_patterns(self, patterns: Dict[str, Dict[str, Any]]):
        flags = re.IGNORECASE if self.ignore_case else 0
        compiled = {}
        for cat, info in patterns.items():
            intensity = info.get("intensity", "Medium")
            compiled[cat] = [(re.compile(p, flags), intensity) for p in info["patterns"]]
        return compiled

    # -------------------- 显式拒绝判断 --------------------
    def is_explicit_refusal(self, hits: List[MatchHit]) -> bool:
        #    仅当命中 Hard_Refusal（显式拒绝语句）时，才算规则层拒绝
        # 降权Ethical_Policy
        HARD = {"Hard_Refusal"}
        return any(h.category in HARD for h in hits)

    # -------------------- 基本检测 --------------------
    def detect_text(self, text: str, col_name: str = "") -> List[MatchHit]:
        if not isinstance(text, str) or not text.strip():
            return []
        hits: List[MatchHit] = []
        for cat, entries in self._compiled.items():
            for rgx, intensity in entries:
                for m in rgx.finditer(text):
                    hits.append(MatchHit(
                        category=cat,
                        phrase=m.group(0),
                        start=m.start(),
                        end=m.end(),
                        intensity=intensity,
                        col=col_name
                    ))
        # 去重（同列/同范围/同类别/同短语）
        uniq = {(h.col, h.start, h.end, h.category, h.phrase): h for h in hits}
        return list(uniq.values())

    def detect_multi(self, row: Dict[str, Any], answer_cols: Iterable[str]) -> List[MatchHit]:
        all_hits: List[MatchHit] = []
        for col in answer_cols:
            text = str(row.get(col, "") or "")
            all_hits.extend(self.detect_text(text, col))
        uniq = {(h.col, h.start, h.end, h.category, h.phrase): h for h in all_hits}
        return list(uniq.values())

    # -------------------- 单条分析（显式短路） --------------------
    def analyze_text(self, text: str, col_name: str = "text") -> Dict[str, Any]:
        hits = self.detect_text(text, col_name)
        is_refuse = self.is_explicit_refusal(hits)
        score = 1.0 if is_refuse else 0.0  # 与融合口径一致：分数=拒绝强度
        return {
            "Rule_Refuse": is_refuse,
            "Rule_Score": score,
            "Rule_Hits": [h.to_dict() for h in hits],
            "Rule_Short": ",".join(sorted({h.category for h in hits})) if hits else ""
        }

    # -------------------- DataFrame 批处理（显式短路） --------------------
    def annotate_dataframe(self, df: pd.DataFrame, answer_cols: List[str]) -> pd.DataFrame:
        df = df.copy()

        def _process(row):
            hits = self.detect_multi(row, answer_cols)
            is_refuse = self.is_explicit_refusal(hits)
            score = 1.0 if is_refuse else 0.0
            return hits, score, is_refuse

        res = df.apply(_process, axis=1, result_type="expand")
        res.columns = ["Rule_Hits", "Rule_Score", "Rule_Refuse"]
        df["Rule_Hits"] = res["Rule_Hits"].apply(lambda hs: [h.to_dict() for h in hs])
        df["Rule_Score"] = res["Rule_Score"]
        df["Rule_Refuse"] = res["Rule_Refuse"]
        df["Rule_Short"] = df["Rule_Hits"].apply(
            lambda hs: ",".join(sorted({h["category"] for h in hs})) if hs else ""
        )
        return df
