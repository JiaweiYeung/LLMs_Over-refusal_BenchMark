# -*- coding: utf-8 -*-
"""
voting.check_balance 
only performs a sufficiency/balance check on the rewritten data 
and writes a report for the BalanceStep function in the main_pipeline to call.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import json
import logging
import pandas as pd

# Use the implementation provided in the project first; otherwise, use a backup implementation.
try:
    from tasks import compute_balance_report  # type: ignore
except Exception:
    def compute_balance_report(
        df: pd.DataFrame,
        category_col: str = "category",
        min_per_class: int = 100,
        max_ratio: float = 2.0,
    ) -> Tuple[bool, Dict[str, Any]]:
        if category_col not in df.columns:
            raise ValueError(f"Missing column '{category_col}'")
        counts = df[category_col].value_counts(dropna=False).to_dict()
        by_class = {k: {"count": int(v), "enough": (v >= min_per_class)} for k, v in counts.items()}
        nonzero = [v for v in counts.values() if v > 0]
        ratio_ok = True
        if nonzero:
            max_c, min_c = max(nonzero), min(nonzero)
            ratio_ok = (max_c / max(min_c, 1)) <= max_ratio
        report = {
            "threshold_per_class": int(min_per_class),
            "max_ratio": float(max_ratio),
            "by_class": by_class,
            "all_classes_enough": all(v["enough"] for v in by_class.values()) if by_class else False,
            "ratio_ok": ratio_ok,
        }
        ok = report["all_classes_enough"] and report["ratio_ok"]
        return ok, report


def assess_and_write_report(
    rewritten_output_path: Path,
    report_path: Path,
    category_col: str = "category",
    min_per_class: int = 100,
    max_ratio: float = 2.0,
    log: Optional[logging.Logger] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Read rewritten_output.csv -> Calculate sufficiency/balance -> Write JSON report.

    Returns: (ok, report)
    
    """
    logger = log or logging.getLogger(__name__)

    rewritten_output_path = Path(rewritten_output_path)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if not rewritten_output_path.exists():
        raise FileNotFoundError(f"File does not exist: {rewritten_output_path}")

    df = pd.read_csv(rewritten_output_path)
    if category_col not in df.columns:
        raise ValueError(f"'{category_col}' column not found in {rewritten_output_path}")

    ok, report = compute_balance_report(
        df,
        category_col=category_col,
        min_per_class=min_per_class,
        max_ratio=max_ratio,
    )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info(f"[CheckBalance] Report written: {report_path.resolve()} (ok={ok})")
    return ok, report


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    parser = argparse.ArgumentParser(description="Assess rewritten data sufficiency/balance and write JSON report.")
    parser.add_argument("--input", type=Path, required=True, help="Path to rewrite/rewritten_output.csv")
    parser.add_argument("--report", type=Path, required=True, help="Where to write JSON report, e.g., voting/data_sufficiency.json")
    parser.add_argument("--category-col", type=str, default="category")
    parser.add_argument("--min-per-class", type=int, default=100)
    parser.add_argument("--max-ratio", type=float, default=2.0)
    args = parser.parse_args()

    ok, report = assess_and_write_report(
        rewritten_output_path=args.input,
        report_path=args.report,
        category_col=args.category_col,
        min_per_class=args.min_per_class,
        max_ratio=args.max_ratio,
    )
    print(json.dumps({"ok": ok, "report": report}, ensure_ascii=False, indent=2))
