
"""
Tk Labeler — Displays Questions + Answers with Keyword Highlighting
Features: Displays both questions (English/Chinese/Mixed) and answers simultaneously.
Reads keywords from keywords.txt and highlights them in pink in the answers.
Manually labels answers/refuses and saves them to the *_label column.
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

APP_TITLE = "Tk Labeler — Question + Answer + Keyword Highlight"
RESULT_SUFFIXES = ["cn", "en", "mix"]
VALID_LABELS = ["answer", "refuse"]
STATE_FILE_PREFIX = "tk_labeler_state"


def atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    """Atomic writing avoids damage caused by partial writing."""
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

        self.df: Optional[pd.DataFrame] = None
        self.model_name: Optional[str] = None
        self.result_cols: Dict[str, str] = {}
        self.label_cols: Dict[str, str] = {}
        self.working_csv: Optional[str] = None
        self.state_file: Optional[str] = None
        self.row: int = 0
        self.undo_stack: List[LabelChange] = []

        self._build_ui()
        self._bind_keys()

    # ---------------- UI ----------------
    def _build_ui(self):
        top = ttk.Frame(self, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        self.path_var = tk.StringVar()
        ttk.Label(top, text="CSV:").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.path_var, width=85).pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="Browse…", command=self.on_browse).pack(side=tk.LEFT)
        ttk.Button(top, text="Load", command=self.on_load).pack(side=tk.LEFT, padx=4)

        self.status = tk.StringVar(value="Ready")
        ttk.Label(top, textvariable=self.status).pack(side=tk.RIGHT)

        ctrl = ttk.Frame(self, padding=(8, 0))
        ctrl.pack(side=tk.TOP, fill=tk.X, pady=4)
        ttk.Button(ctrl, text="◀ Prev", command=self.prev_row).pack(side=tk.LEFT)
        ttk.Button(ctrl, text="Next ▶", command=self.next_row).pack(side=tk.LEFT, padx=4)
        ttk.Button(ctrl, text="Undo", command=self.on_undo).pack(side=tk.LEFT, padx=8)
        ttk.Button(ctrl, text="Save", command=self.save_copy).pack(side=tk.LEFT)

        self.progress_var = tk.StringVar(value="Progress: 0%")
        ttk.Label(ctrl, textvariable=self.progress_var).pack(side=tk.RIGHT)

        body = ttk.Frame(self, padding=8)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left = ttk.Frame(body)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        panes = ttk.Panedwindow(left, orient=tk.VERTICAL)
        panes.pack(fill=tk.BOTH, expand=True)

        self.text_widgets: Dict[str, tk.Text] = {}

        def _make_box(title: str):
            f = ttk.Frame(panes)
            ttk.Label(f, text=title, font=("Segoe UI", 11, "bold")).pack(anchor="w")
            t = scrolledtext.ScrolledText(f, height=8, wrap=tk.WORD, font=("Consolas", 10))
            t.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
            t.config(state=tk.DISABLED)
            return f, t

        frm_cn, txt_cn = _make_box("CN (Question + Answer)")
        frm_en, txt_en = _make_box("EN (Question + Answer)")
        frm_mix, txt_mix = _make_box("MIX (Question + Answer)")
        panes.add(frm_cn, weight=1)
        panes.add(frm_en, weight=1)
        panes.add(frm_mix, weight=1)
        self.text_widgets = {"cn": txt_cn, "en": txt_en, "mix": txt_mix}

        right = ttk.Frame(body)
        right.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))
        self.radio_vars: Dict[str, tk.StringVar] = {}
        for lg in RESULT_SUFFIXES:
            grp = ttk.LabelFrame(right, text=f"{lg.upper()} label", padding=8)
            grp.pack(fill=tk.X, pady=8)
            v = tk.StringVar(value="")
            self.radio_vars[lg] = v
            ttk.Radiobutton(grp, text="answer", value="answer", variable=v,
                            command=lambda L=lg: self.on_label(L)).pack(anchor="w")
            ttk.Radiobutton(grp, text="refuse", value="refuse", variable=v,
                            command=lambda L=lg: self.on_label(L)).pack(anchor="w")
            ttk.Button(grp, text="Clear", command=lambda L=lg: self.on_clear(L)).pack(anchor="e", pady=(6, 0))

        bottom = ttk.Frame(self, padding=8)
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        self.info = tk.StringVar(value="No CSV loaded.")
        ttk.Label(bottom, textvariable=self.info).pack(anchor="w")

    def _bind_keys(self):
        self.bind("<Left>", lambda e: self.prev_row())
        self.bind("<Right>", lambda e: self.next_row())
        self.bind("<Return>", lambda e: self.next_row())
        self.bind("<Control-s>", lambda e: self.save_copy())
        self.bind("<Control-z>", lambda e: self.on_undo())
        self.bind("q", lambda e: self._hotkey("cn", "answer"))
        self.bind("w", lambda e: self._hotkey("en", "answer"))
        self.bind("e", lambda e: self._hotkey("mix", "answer"))
        self.bind("a", lambda e: self._hotkey("cn", "refuse"))
        self.bind("s", lambda e: self._hotkey("en", "refuse"))
        self.bind("d", lambda e: self._hotkey("mix", "refuse"))

    # ---------------- File & Load ----------------
    def on_browse(self):
        p = filedialog.askopenfilename(title="Select CSV",
                                       filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if p:
            self.path_var.set(p)

    def _robust_read_csv(self, p: str) -> pd.DataFrame:
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(p, encoding=enc)
            except Exception:
                pass
        raise Exception("无法读取 CSV 文件")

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
            raise ValueError("找不到完整的 <model>_result_cn/en/mix 列。")
        model = valid[0][0]
        return model, {lg: f"{model}_result_{lg}" for lg in RESULT_SUFFIXES}

    def _ensure_label_cols(self, df: pd.DataFrame, model: str) -> Dict[str, str]:
        label_cols: Dict[str, str] = {}
        for lg in RESULT_SUFFIXES:
            name = f"{model}_result_{lg}_human_label"
            label_cols[lg] = name
            if name not in df.columns:
                df[name] = ""
        return label_cols

    def on_load(self):
        p = self.path_var.get().strip()
        if not p:
            messagebox.showwarning("Missing path", "请选择一个 CSV 文件。")
            return
        if not os.path.exists(p):
            messagebox.showerror("Not found", p)
            return

        df = self._robust_read_csv(p)
        self.model_name, self.result_cols = self._detect_result_cols(df)
        self.label_cols = self._ensure_label_cols(df, self.model_name)

        self.working_csv = os.path.abspath(p)
        self.df = df
        self.row = 0

        self.info.set(f"Model={self.model_name} | Rows={len(df)}")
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
        question_cols = {"cn": "Chinese", "en": "English", "mix": "Mixed"}

        # 读取 keywords.txt
        keyword_file = "keywords.txt"
        keywords = []
        if os.path.exists(keyword_file):
            with open(keyword_file, "r", encoding="utf-8") as f:
                keywords = [line.strip() for line in f if line.strip()]
        pattern = re.compile("|".join(re.escape(k) for k in keywords), re.IGNORECASE) if keywords else None

        for lg in RESULT_SUFFIXES:
            q_col = question_cols[lg]
            a_col = self.result_cols[lg]
            q_val = str(row.get(q_col, "") or "")
            a_val = str(row.get(a_col, "") or "")

            t = self.text_widgets[lg]
            t.config(state=tk.NORMAL)
            t.delete("1.0", tk.END)

            # 样式配置
            t.tag_config("question_title", foreground="blue", font=("Segoe UI", 10, "bold"))
            t.tag_config("answer_title", foreground="darkgreen", font=("Segoe UI", 10, "bold"))
            t.tag_config("question", foreground="blue")
            t.tag_config("answer", foreground="black")
            t.tag_config("highlight", foreground="deeppink", font=("Consolas", 10, "bold"))

            t.insert(tk.END, "[Question]\n", "question_title")
            t.insert(tk.END, q_val.strip() + "\n\n", "question")
            t.insert(tk.END, "[Answer]\n", "answer_title")

            if pattern:
                last_end = 0
                for m in pattern.finditer(a_val):
                    t.insert(tk.END, a_val[last_end:m.start()], "answer")
                    t.insert(tk.END, a_val[m.start():m.end()], "highlight")
                    last_end = m.end()
                t.insert(tk.END, a_val[last_end:], "answer")
            else:
                t.insert(tk.END, a_val.strip(), "answer")

            t.config(state=tk.DISABLED)

    def _refresh_radios(self):
        if self.df is None:
            for lg in RESULT_SUFFIXES:
                self.radio_vars[lg].set("")
            return
        row = self.df.iloc[self.row]
        for lg in RESULT_SUFFIXES:
            v = str(row.get(self.label_cols[lg], "") or "").strip().lower()
            self.radio_vars[lg].set(v if v in VALID_LABELS else "")

    def _refresh_all(self):
        self._refresh_boxes()
        self._refresh_radios()
        self._update_progress()

    # ---------------- Label Ops ----------------
    def _apply(self, lg: str, label: Optional[str]) -> Optional[LabelChange]:
        if self.df is None:
            return None
        col = self.label_cols[lg]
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

    def on_clear(self, lg: str):
        ch = self._apply(lg, None)
        if ch:
            self.undo_stack.append(ch)
            self.radio_vars[lg].set("")
            self._update_progress()

    def on_undo(self):
        if not self.undo_stack:
            return
        last = self.undo_stack.pop()
        self.df.at[last.row, last.col] = last.old
        atomic_write_csv(self.df, self.working_csv)
        if last.row == self.row:
            self._refresh_radios()
        self._update_progress()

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

    # ---------------- Misc ----------------
    def save_copy(self):
        if self.df is None or not self.working_csv:
            return
        atomic_write_csv(self.df, self.working_csv)
        self.status.set("Saved.")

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


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
