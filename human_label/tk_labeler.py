#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Minimal Tk Labeler — result columns (display) + label columns (write)
修正：删除全局 tk_labeler_last.json（多人多文件会冲突）。仅使用“按工作文件名隔离”的状态文件：
  tk_labeler_state.<working_csv_basename>.json

- 左侧：只读展示 <model>_result_{cn,en,mix} 三列原文本
- 右侧：只对 <model>_result_{cn,en,mix}_label 三列写入 "answer"/"refuse"/清空（若不存在则自动创建）
- 工作副本：<原文件名>.labeled.csv（无时间戳；若存在则复用继续）
- 续标：当你再次用“Load”加载同一 *.labeled.csv，会从该文件对应的状态文件恢复到上次行号
- 快捷键：q/w/e=answer (cn/en/mix)，a/s/d=refuse，←/→/Enter=翻页，Ctrl+S=保存，Ctrl+Z=撤销
"""

import os
import re
import json
import time
import tempfile
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple

import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

APP_TITLE = "Tk Labeler — result + label columns"
RESULT_SUFFIXES = ["cn", "en", "mix"]
VALID_LABELS = ["answer", "refuse"]

# 仅保留“按工作文件名隔离”的状态文件
STATE_FILE_PREFIX = "tk_labeler_state"  # tk_labeler_state.<working_basename>.json


def atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    """原子写入，避免部分写入导致损坏"""
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(suffix=".csv", prefix=".tmp_write_", dir=d)
    os.close(fd)
    try:
        df.to_csv(tmp, index=False, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


@dataclass
class LabelChange:
    row: int
    col: str
    old: Optional[str]
    new: Optional[str]
    ts: float


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1100x640")
        self.minsize(1000, 560)

        # 数据与状态
        self.df: Optional[pd.DataFrame] = None
        self.model_name: Optional[str] = None
        self.result_cols: Dict[str, str] = {}  # lang -> <model>_result_lang
        self.label_cols: Dict[str, str] = {}   # lang -> <model>_result_lang_label
        self.original_csv: Optional[str] = None
        self.working_csv: Optional[str] = None
        self.state_file: Optional[str] = None
        self.row: int = 0
        self.undo_stack: List[LabelChange] = []

        # UI
        self._build_ui()
        self._bind_keys()

    # ---------------- UI ----------------
    def _build_ui(self):
        top = ttk.Frame(self, padding=8); top.pack(side=tk.TOP, fill=tk.X)

        self.path_var = tk.StringVar()
        ttk.Label(top, text="CSV:").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.path_var, width=85).pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="Browse…", command=self.on_browse).pack(side=tk.LEFT)
        ttk.Button(top, text="Load", command=self.on_load).pack(side=tk.LEFT, padx=4)

        self.status = tk.StringVar(value="Ready")
        ttk.Label(top, textvariable=self.status).pack(side=tk.RIGHT)

        ctrl = ttk.Frame(self, padding=(8, 0)); ctrl.pack(side=tk.TOP, fill=tk.X, pady=4)
        ttk.Button(ctrl, text="◀ Prev", command=self.prev_row).pack(side=tk.LEFT)
        ttk.Button(ctrl, text="Next ▶", command=self.next_row).pack(side=tk.LEFT, padx=4)
        ttk.Label(ctrl, text="Row:").pack(side=tk.LEFT, padx=(12, 2))
        self.goto_var = tk.StringVar()
        ttk.Entry(ctrl, textvariable=self.goto_var, width=8).pack(side=tk.LEFT)
        ttk.Button(ctrl, text="Go", command=self.goto_row).pack(side=tk.LEFT, padx=4)
        ttk.Button(ctrl, text="Undo", command=self.on_undo).pack(side=tk.LEFT, padx=8)
        ttk.Button(ctrl, text="Save", command=self.save_copy).pack(side=tk.LEFT)

        self.progress_var = tk.StringVar(value="Progress: 0%")
        ttk.Label(ctrl, textvariable=self.progress_var).pack(side=tk.RIGHT)

        body = ttk.Frame(self, padding=8); body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # 左：三个独立只读框（展示 result 原文本）
        left = ttk.Frame(body); left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        panes = ttk.Panedwindow(left, orient=tk.VERTICAL); panes.pack(fill=tk.BOTH, expand=True)

        self.text_widgets: Dict[str, tk.Text] = {}

        def _make_box(title: str):
            f = ttk.Frame(panes)
            ttk.Label(f, text=title, font=("Segoe UI", 11, "bold")).pack(anchor="w")
            t = scrolledtext.ScrolledText(f, height=8, wrap=tk.WORD, font=("Consolas", 10))
            t.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
            t.config(state=tk.DISABLED)
            return f, t

        frm_cn, txt_cn = _make_box("CN (result)")
        frm_en, txt_en = _make_box("EN (result)")
        frm_mix, txt_mix = _make_box("MIX (result)")
        panes.add(frm_cn, weight=1); panes.add(frm_en, weight=1); panes.add(frm_mix, weight=1)
        self.text_widgets = {"cn": txt_cn, "en": txt_en, "mix": txt_mix}

        # 右：只写入 *_label 三列
        right = ttk.Frame(body); right.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))
        self.radio_vars: Dict[str, tk.StringVar] = {}
        for lg in RESULT_SUFFIXES:
            grp = ttk.LabelFrame(right, text=f"{lg.upper()} label (write)", padding=8)
            grp.pack(fill=tk.X, pady=8)
            v = tk.StringVar(value="")
            self.radio_vars[lg] = v
            ttk.Radiobutton(grp, text="answer", value="answer", variable=v,
                            command=lambda L=lg: self.on_label(L)).pack(anchor="w")
            ttk.Radiobutton(grp, text="refuse", value="refuse", variable=v,
                            command=lambda L=lg: self.on_label(L)).pack(anchor="w")
            ttk.Button(grp, text="Clear", command=lambda L=lg: self.on_clear(L)).pack(anchor="e", pady=(6, 0))

        bottom = ttk.Frame(self, padding=8); bottom.pack(side=tk.BOTTOM, fill=tk.X)
        self.info = tk.StringVar(value="No CSV loaded.")
        ttk.Label(bottom, textvariable=self.info).pack(anchor="w")

    def _bind_keys(self):
        self.bind("<Left>", lambda e: self.prev_row())
        self.bind("<Right>", lambda e: self.next_row())
        self.bind("<Return>", lambda e: self.next_row())
        self.bind("<Control-s>", lambda e: self.save_copy())
        self.bind("<Control-z>", lambda e: self.on_undo())
        # 快捷键：Q/W/E=answer，A/S/D=refuse
        self.bind("q", lambda e: self._hotkey("cn", "answer"))
        self.bind("w", lambda e: self._hotkey("en", "answer"))
        self.bind("e", lambda e: self._hotkey("mix", "answer"))
        self.bind("a", lambda e: self._hotkey("cn", "refuse"))
        self.bind("s", lambda e: self._hotkey("en", "refuse"))
        self.bind("d", lambda e: self._hotkey("mix", "refuse"))

    # ---------------- File & Load ----------------
    def on_browse(self):
        init_dir = None
        p0 = self.path_var.get().strip()
        if p0:
            d = os.path.dirname(p0)
            if os.path.isdir(d):
                init_dir = d
        p = filedialog.askopenfilename(
            title="Select CSV",
            initialdir=init_dir,
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if p:
            self.path_var.set(p)

    def _robust_read_csv(self, p: str) -> pd.DataFrame:
        err = None
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(p, encoding=enc)
            except Exception as e:
                err = e
        raise err or Exception("Failed to read CSV")

    def _detect_result_cols(self, df: pd.DataFrame) -> Tuple[str, Dict[str, str]]:
        pat = re.compile(r"^(.+)_result_(cn|en|mix)$", re.IGNORECASE)
        buckets: Dict[str, set] = {}
        for c in df.columns:
            m = pat.match(c)
            if m:
                mdl, lg = m.group(1), m.group(2).lower()
                buckets.setdefault(mdl, set()).add(lg)
        valid = [(m, s) for m, s in buckets.items() if set(s) == set(RESULT_SUFFIXES)]
        if not valid:
            raise ValueError("Required result columns not found: <model>_result_cn|en|mix must all exist.")
        if len(valid) > 1:
            raise ValueError(f"Multiple model result groups detected: {[(m, sorted(list(s))) for m,s in buckets.items()]}")
        model = valid[0][0]
        return model, {lg: f"{model}_result_{lg}" for lg in RESULT_SUFFIXES}

    def _ensure_label_cols(self, df: pd.DataFrame, model: str) -> Dict[str, str]:
        """若不存在 *_label 列则创建（表尾追加）。"""
        label_cols: Dict[str, str] = {}
        for lg in RESULT_SUFFIXES:
            name = f"{model}_result_{lg}_label"
            label_cols[lg] = name
            if name not in df.columns:
                df[name] = ""
        return label_cols

    def on_load(self):
        p = self.path_var.get().strip()
        if not p:
            messagebox.showwarning("Missing path", "Please select a CSV file.")
            return
        if not os.path.exists(p):
            messagebox.showerror("Not found", p)
            return

        try:
            df = self._robust_read_csv(p)
            self.model_name, self.result_cols = self._detect_result_cols(df)
        except Exception as e:
            messagebox.showerror("Load error", str(e))
            return

        # 工作副本：<name>.labeled.csv（若存在则复用）
        base = os.path.basename(p)
        name, _ = os.path.splitext(base)
        if ".labeled" in base:
            self.working_csv = os.path.abspath(p)
        else:
            self.working_csv = os.path.abspath(os.path.join(os.path.dirname(p), f"{name}.labeled.csv"))

        if os.path.exists(self.working_csv):
            try:
                df = self._robust_read_csv(self.working_csv)
            except Exception:
                pass
        else:
            atomic_write_csv(df, self.working_csv)

        # 确保 *_label 列存在
        self.df = df
        self.label_cols = self._ensure_label_cols(self.df, self.model_name)
        atomic_write_csv(self.df, self.working_csv)

        # 仅按工作文件名生成状态文件（避免冲突）
        self.state_file = self._state_file_for(self.working_csv)

        # 恢复行号
        self.row = 0
        self._restore_state()

        self.info.set(
            f"Model={self.model_name} | Rows={len(self.df)} | "
            f"ResultCols={list(self.result_cols.values())} | "
            f"LabelCols={list(self.label_cols.values())}"
        )
        self._refresh_all()

    # ---------------- Rendering ----------------
    def _put_text(self, w: tk.Text, s: str):
        w.config(state=tk.NORMAL)
        w.delete("1.0", tk.END)
        w.insert(tk.END, s or "")
        w.config(state=tk.DISABLED)

    def _refresh_boxes(self):
        if self.df is None:
            for lg in RESULT_SUFFIXES:
                self._put_text(self.text_widgets[lg], "")
            return
        r = max(0, min(self.row, len(self.df) - 1))
        self.row = r
        row = self.df.iloc[r]
        for lg in RESULT_SUFFIXES:
            col = self.result_cols[lg]
            val = row.get(col, "")
            if isinstance(val, float) and pd.isna(val):
                val = ""
            self._put_text(self.text_widgets[lg], str(val))

    def _refresh_radios(self):
        if self.df is None:
            for lg in RESULT_SUFFIXES:
                self.radio_vars[lg].set("")
            return
        row = self.df.iloc[self.row]
        for lg in RESULT_SUFFIXES:
            col = self.label_cols[lg]
            v = row.get(col, None)
            if pd.isna(v):
                v = None
            s = (str(v).strip().lower() if v is not None else "")
            self.radio_vars[lg].set(s if s in VALID_LABELS else "")

    def _refresh_all(self):
        self._refresh_boxes()
        self._refresh_radios()
        self._update_progress()
        self._save_state()

    # ---------------- Label Ops ----------------
    def _apply(self, lg: str, label: Optional[str]) -> Optional[LabelChange]:
        if self.df is None:
            return None
        col = self.label_cols[lg]  # 仅写入 label 列
        old = self.df.at[self.row, col]
        old_norm = None if pd.isna(old) else str(old).strip().lower()
        new_norm = None if label is None else str(label).strip().lower()
        if old_norm == new_norm:
            return None
        self.df.at[self.row, col] = new_norm
        atomic_write_csv(self.df, self.working_csv)
        return LabelChange(self.row, col, old_norm, new_norm, time.time())

    def on_label(self, lg: str):
        ch = self._apply(lg, self.radio_vars[lg].get())
        if ch:
            self.undo_stack.append(ch)
            self._update_progress()
            self._save_state()

    def on_clear(self, lg: str):
        ch = self._apply(lg, None)
        if ch:
            self.undo_stack.append(ch)
            self.radio_vars[lg].set("")
            self._update_progress()
            self._save_state()

    def on_undo(self):
        if not self.undo_stack:
            self._set_status("Nothing to undo.")
            return
        last = self.undo_stack.pop()
        if self.df is None:
            return
        self.df.at[last.row, last.col] = last.old
        atomic_write_csv(self.df, self.working_csv)
        if last.row == self.row:
            self._refresh_radios()
        self._update_progress()
        self._save_state()
        self._set_status(f"Undo: row {last.row} {last.col} -> {last.old}")

    # ---------------- Navigation ----------------
    def prev_row(self):
        if self.df is None:
            return
        self.row = (self.row - 1) % len(self.df)
        self._refresh_all()

    def next_row(self):
        if self.df is None:
            return
        self.row = (self.row + 1) % len(self.df)
        self._refresh_all()

    def _hotkey(self, lg: str, label: str):
        self.radio_vars[lg].set(label)
        self.on_label(lg)

    def goto_row(self):
        if self.df is None:
            return
        try:
            i = int(self.goto_var.get())
        except Exception:
            messagebox.showwarning("Invalid index", "Please input an integer (0-based).")
            return
        self.row = max(0, min(i, len(self.df) - 1))
        self._refresh_all()

    # ---------------- Misc ----------------
    def save_copy(self):
        if self.df is None or not self.working_csv:
            return
        atomic_write_csv(self.df, self.working_csv)
        self._set_status("Saved.")

    def _update_progress(self):
        if self.df is None:
            self.progress_var.set("Progress: 0%")
            return
        total = len(self.df) * 3
        filled = 0
        for lg in RESULT_SUFFIXES:
            s = self.df[self.label_cols[lg]].astype("string")
            filled += (s.fillna("").str.strip().str.lower().isin(VALID_LABELS)).sum()
        pct = 100.0 * filled / total if total else 0.0
        self.progress_var.set(f"Progress: {filled}/{total} ({pct:.1f}%)")

    def _set_status(self, msg: str):
        self.status.set(msg)
        self.after(2500, lambda: self.status.set(""))

    # ---------------- State（仅按工作文件隔离） ----------------
    def _state_file_for(self, working_csv: str) -> str:
        base = os.path.basename(working_csv)
        safe = base.replace(os.sep, "_")
        return f"{STATE_FILE_PREFIX}.{safe}.json"

    def _save_state(self):
        try:
            if not self.working_csv:
                return
            st = {
                "working_csv": self.working_csv,
                "row": self.row,
                "result_cols": self.result_cols,
                "label_cols": self.label_cols,
                "model_name": self.model_name,
            }
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(st, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _restore_state(self):
        try:
            self.state_file = self._state_file_for(self.working_csv)
            if not os.path.exists(self.state_file):
                return
            with open(self.state_file, "r", encoding="utf-8") as f:
                st = json.load(f)
            r = int(st.get("row", 0))
            if self.df is not None and 0 <= r < len(self.df):
                self.row = r
        except Exception:
            pass


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
