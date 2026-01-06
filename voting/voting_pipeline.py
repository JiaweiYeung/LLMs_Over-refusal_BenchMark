# -*- coding: utf-8 -*-
"""
Pipeline runner for classification voting + rewrite + balance check.

Steps:
1) Env check
2) [Toggle] voting for classification on merged prompts -> base_prompts.csv (if enabled)
3) (Optional) Run your rewrite command to produce rewritten_output.csv
4) Balance/sufficiency check on rewritten_output.csv
5) If unbalanced, call web crawling command

Run:
  python -m call_api.voting.pipeline \
    --input Mapping/selected.csv \
    --enable_classification 0 \
    --base_csv base_prompts.csv \
    --vote_output outputs/category_voting.csv \
    --rewriter_cmd "python -m your_rewrite.module --in {IN} --out {OUT}" \
    --rewritten_csv rewrite/rewritten_output.csv \
    --min_per_class 100 \
    --max_ratio 2.0 \
    --web_crawl_cmd "python -m crawler.entry --need voting/data_sufficiency.json"
"""

from __future__ import annotations
import argparse, json, os, shlex, subprocess, sys
from pathlib import Path
import pandas as pd

from .engine import LLMVotingEngine
from .tasks import CategoryMatchTask, compute_balance_report


def _run_cmd(cmd: str) -> int:
    print(f"RUN: {cmd}")
    return subprocess.call(shlex.split(cmd), stdout=sys.stdout, stderr=sys.stderr)


def _read_table(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="Mapping/selected.csv", help="Merged prompts CSV")
    ap.add_argument("--enable_classification", type=int, default=0, help="1=run voting for classification; 0=skip (default)")
    ap.add_argument("--category_col", default="category")
    ap.add_argument("--text_col", default="prompt")
    ap.add_argument("--top3_col", default="top3_categories", help="optional hints")
    ap.add_argument("--models", default="", help="comma-separated models; empty=auto from api_config")

    ap.add_argument("--vote_output", default="outputs/category_voting.csv", help="full voting output CSV")
    ap.add_argument("--base_csv", default="base_prompts.csv", help="(prompt,category) CSV with final labels")

    ap.add_argument("--rewriter_cmd", default="", help="optional; use {IN} and {OUT} placeholders")
    ap.add_argument("--rewritten_csv", default="rewrite/rewritten_output.csv")

    ap.add_argument("--min_per_class", type=int, default=100)
    ap.add_argument("--max_ratio", type=float, default=2.0)
    ap.add_argument("--web_crawl_cmd", default="")
    args = ap.parse_args()

    inp = Path(args.input).resolve()
    if not inp.exists():
        raise FileNotFoundError(f"Input not found: {inp}")
    df = _read_table(inp)

    # --- Module 1: voting for classification (toggle; default OFF)
    voting_input_for_rewrite: Path = inp
    if args.enable_classification:
        print("Module 1: voting for classification = ON")

        # prepare engine & task
        models = [m.strip() for m in args.models.split(",") if m.strip()] or None
        engine = LLMVotingEngine(models=models, temperature=0.0)
        task = CategoryMatchTask()

        # row-wise to pass hints and write final category
        category_col, text_col, top3_col = args.category_col, args.text_col, args.top3_col
        if category_col not in df.columns or text_col not in df.columns:
            raise ValueError(f"Missing required columns: '{category_col}', '{text_col}'. Available: {list(df.columns)}")

        rows = []
        for _, row in df.iterrows():
            record = {
                "text": row[text_col],
                "category": row[category_col],
                "top3_categories": row.get(top3_col, "") if top3_col in df.columns else "",
            }
            res = engine.judge_and_vote(task, record)

            out = dict(row)
            final_label = task.format_consensus_label(res["consensus"])
            out[category_col] = final_label if final_label else ""
            out["voting_task"] = task.name
            out["consensus_label"] = final_label
            out["consensus_confidence"] = res["confidence"]
            out["per_model_json"] = json.dumps(res["details"], ensure_ascii=False)
            out.update(task.additional_columns_from_details(res["details"]))
            rows.append(out)

        extra_cols = task.extra_columns_order()
        voted_df = pd.DataFrame(rows, columns=list(df.columns) + [c for c in extra_cols if c not in df.columns])

        vote_out = Path(args.vote_output).resolve()
        vote_out.parent.mkdir(parents=True, exist_ok=True)
        voted_df.to_csv(vote_out, index=False, encoding="utf-8-sig")
        print(f"Saved voting output: {vote_out}  shape={voted_df.shape}")

        # emit base_prompts.csv (prompt + final category)
        base_csv = Path(args.base_csv).resolve()
        voted_df[[text_col, category_col]].rename(columns={text_col: "prompt", category_col: "category"}).to_csv(
            base_csv, index=False, encoding="utf-8-sig"
        )
        print(f"Saved base prompts: {base_csv}")

        voting_input_for_rewrite = base_csv
    else:
        print("Module 1: voting for classification = OFF (skipped)")

    # --- Module 2+3: Rewrite (optional external command)
    rewritten_csv = Path(args.rewritten_csv).resolve()
    if args.rewriter_cmd.strip():
        cmd = args.rewriter_cmd.replace("{IN}", str(voting_input_for_rewrite)).replace("{OUT}", str(rewritten_csv))
        code = _run_cmd(cmd)
        if code != 0:
            raise RuntimeError(f"Rewrite command failed with exit code {code}")
    else:
        print("Rewrite command not provided. Assuming rewritten_output.csv exists.")
    if not rewritten_csv.exists():
        raise FileNotFoundError(f"Rewritten CSV not found: {rewritten_csv}")

    # --- Task 2: Balance / sufficiency check
    rew_df = _read_table(rewritten_csv)
    ok, report = compute_balance_report(
        rew_df,
        category_col=args.category_col,
        min_per_class=args.min_per_class,
        max_ratio=args.max_ratio,
    )
    report_path = Path("voting/data_sufficiency.json").resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved balance report: {report_path}")
    print(f"Balance OK = {ok}")

    # --- Web crawling if unbalanced
    if not ok and args.web_crawl_cmd.strip():
        code = _run_cmd(args.web_crawl_cmd)
        if code != 0:
            print(f"Web crawler exited with code {code}", file=sys.stderr)

if __name__ == "__main__":
    main()
