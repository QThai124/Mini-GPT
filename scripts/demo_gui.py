"""Offline desktop app: one model that continues Vietnamese text. No web server, account or API key.

Decoding is fixed to ``inference.defaults.app_settings`` (greedy with repetition filters). When the
local Wikipedia reference index is installed, the opening of the prompt subject's article is read
before the prompt (``inference.grounding``) and the status line names the article.
"""

import argparse
from dataclasses import replace
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from inference.defaults import MODEL_DIR, app_grounding, app_settings, default_continuation_bundle, free_settings
from inference.engine import InferenceEngine
from inference.grounding import DEFAULT_INDEX, installed_reference
from inference.prompt_check import warning_text
from inference.results import suggested_result_path
from train.common import read_json, write_json

READY = "Sẵn sàng. Nhập đoạn mở đầu rồi bấm Viết tiếp. Mô hình viết tiếp văn bản, không trả lời câu hỏi như chatbot."
STOPS = {
    'max_new_tokens': 'đạt độ dài đã chọn',
    'eos': 'kết thúc văn bản',
    'cancelled': 'đã dừng',
    'sentence_end': 'hết câu',
}


class DemoApp:
    def __init__(self, root, bundle, *, parent=None, reference=None):
        self.root, self.bundle = root, Path(bundle)
        self.reference = Path(reference) if reference is not None else None
        self.grounding_instance, self.grounding_error = None, None
        self.grounding_lock = threading.Lock()
        if not (self.bundle / 'bundle.json').is_file():
            raise FileNotFoundError(f"Không tìm thấy mô hình ở {self.bundle}. Xem START_HERE.md.")
        descriptor = read_json(self.bundle / 'bundle.json')
        self.context = descriptor['model_config'].get('context_length', 128)
        self.model_name = self.bundle.name
        self.engine_instance, self.result = None, None
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.request_control_states = []
        root.title("Mini-GPT | Viết tiếp văn bản")
        root.configure(bg="#f4f6f9")
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background="#f4f6f9")
        style.configure("TLabel", background="#f4f6f9", foreground="#182537", font=("Segoe UI", 11))
        style.configure("TButton", font=("Segoe UI", 11), padding=8)
        style.configure("TCheckbutton", background="#f4f6f9", foreground="#182537", font=("Segoe UI", 11))
        style.map("TCheckbutton", background=[("active", "#f4f6f9")])
        style.configure("Accent.TButton", background="#175eaa", foreground="white")
        host = parent if parent is not None else root
        header = tk.Frame(host, bg="#13283f", padx=28, pady=20)
        header.pack(fill="x")
        tk.Label(header, text="Mini-GPT", font=("Segoe UI", 25, "bold"), fg="white", bg="#13283f").pack(anchor="w")
        tk.Label(
            header,
            text=f"Viết tiếp văn bản tiếng Việt · mô hình {self.model_name} · chạy hoàn toàn trên máy",
            font=("Segoe UI", 11),
            fg="#c6d7ea",
            bg="#13283f",
        ).pack(anchor="w", pady=(4, 0))
        body = ttk.Frame(host, padding=24)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Đoạn mở đầu", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 7))
        self.prompt = tk.Text(
            body, height=4, font=("Segoe UI", 12), wrap="word", padx=12, pady=10, relief="solid", bd=1
        )
        self.prompt.insert("1.0", "Hà Nội là")
        self.prompt.pack(fill="x")
        controls = ttk.Frame(body)
        controls.pack(fill="x", pady=14)
        ttk.Label(controls, text="Độ dài tối đa (token)").pack(side="left", padx=(0, 8))
        self.tokens = tk.StringVar(value="64")
        self.tokens_entry = ttk.Entry(controls, textvariable=self.tokens, width=6)
        self.tokens_entry.pack(side="left", padx=(0, 20))
        self.sentence_stop = tk.BooleanVar(value=True)
        self.sentence_toggle = ttk.Checkbutton(controls, text="Dừng ở cuối câu", variable=self.sentence_stop)
        self.sentence_toggle.pack(side="left")
        self.start = ttk.Button(controls, text="Viết tiếp", style="Accent.TButton", command=self.generate)
        self.start.pack(side="right")
        self.stop = ttk.Button(controls, text="Dừng", command=self.cancel.set, state="disabled")
        self.stop.pack(side="right", padx=10)
        self.output_label = ttk.Label(body, text="Văn bản sinh", font=("Segoe UI", 12, "bold"))
        self.output_label.pack(anchor="w", pady=(3, 7))
        self.output = tk.Text(
            body,
            height=10,
            font=("Segoe UI", 12),
            wrap="word",
            padx=14,
            pady=12,
            relief="solid",
            bd=1,
            bg="white",
            state="disabled",
        )
        self.status = tk.StringVar(value=READY)
        status_label = ttk.Label(body, textvariable=self.status, wraplength=940, foreground="#496176")
        footer = ttk.Frame(body)
        footer.pack(side='bottom', fill="x")
        ttk.Button(footer, text="Sao chép", command=self.copy).pack(side="left")
        ttk.Button(footer, text="Lưu kết quả", command=self.save).pack(side="left", padx=10)
        ttk.Label(
            footer,
            text="Văn bản do mô hình sinh · có thể tạo thông tin sai · cần kiểm chứng",
            foreground="#677484",
            font=("Segoe UI", 10),
        ).pack(side="right")
        status_label.pack(side='bottom', anchor='w', fill='x', pady=(10, 7))
        self.output.pack(fill='both', expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)
        root.after(300, self.prepare_reference)

    def read_request(self):
        prompt = self.prompt.get("1.0", "end-1c")
        settings = app_settings(
            self.context, max_new_tokens=int(self.tokens.get()), stop_at_sentence_end=self.sentence_stop.get()
        )
        if settings.max_new_tokens > 256:
            raise ValueError("Chọn tối đa 256 token mới.")
        if len(prompt) > 8000:
            raise ValueError("Đoạn mở đầu dài tối đa 8000 ký tự.")
        return prompt, settings

    def engine(self):
        if self.engine_instance is None:
            self.engine_instance = InferenceEngine(self.bundle)
        return self.engine_instance

    def grounding(self):
        """The reference index, opened once; None without one or when it cannot be opened."""
        with self.grounding_lock:
            if self.grounding_instance is None and self.reference is not None and self.grounding_error is None:
                try:
                    self.grounding_instance = app_grounding(self.reference)
                except (OSError, ValueError) as error:
                    self.grounding_error = str(error)
            return self.grounding_instance

    def prepare_reference(self):
        """Open the reference index and build its name table in the background, before the first request."""

        def worker():
            grounding = self.grounding()
            try:
                if grounding is not None:
                    grounding.prepare()
            except Exception:
                pass  # the request that needs the name table builds it again and reports the error

        if self.reference is not None:
            threading.Thread(target=worker, daemon=True).start()

    def generate(self):
        try:
            prompt, settings = self.read_request()
        except (ValueError, TypeError) as error:
            messagebox.showerror("Kiểm tra thiết lập", str(error))
            return
        self.cancel.clear()
        # Keep the visible request identical to the one captured by the worker.
        controls = [self.prompt, self.tokens_entry, self.sentence_toggle]
        self.request_control_states = [(control, str(control.cget('state'))) for control in controls]
        for control in controls:
            control.configure(state='disabled')
        self.start.configure(state="disabled")
        self.stop.configure(state="normal")
        self.status.set("Đang nạp mô hình và sinh văn bản… Bạn có thể bấm Dừng.")

        def worker():
            try:
                begin = time.perf_counter()
                engine = self.engine()
                check = engine.check_prompt(prompt)
                config = replace(settings, use_kv_cache=engine.use_kv_cache)
                grounding = self.grounding()
                result = (
                    grounding.complete(engine, prompt, config, cancel_event=self.cancel)
                    if grounding
                    else engine.complete(prompt, free_settings(config), cancel_event=self.cancel)
                )
                if check is not None:
                    result["prompt_check"] = check
                self.events.put(("result", result, time.perf_counter() - begin))
            except Exception as error:
                self.events.put(("error", str(error), 0))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            kind, value, seconds = self.events.get_nowait()
            for control, state in self.request_control_states:
                control.configure(state=state)
            self.request_control_states = []
            self.start.configure(state="normal")
            self.stop.configure(state="disabled")
            if kind == "error":
                self.status.set("Không thể sinh văn bản. Kiểm tra mô hình và thiết lập.")
                messagebox.showerror("Lỗi", value)
            else:
                self.result = value
                self.output_label.configure(text=f"Văn bản sinh · {value.get('bundle', self.model_name)}")
                self.output.configure(state="normal")
                self.output.delete("1.0", "end")
                self.output.insert("1.0", value["text"])
                self.output.configure(state="disabled")
                note = (
                    f" · dùng {value['config']['context_length']} token cuối của đoạn mở đầu"
                    if value["context_truncated"]
                    else ""
                )
                stop = STOPS.get(value['stop'], value['stop'])
                self.status.set(
                    self.with_warning(
                        value,
                        f"{len(value['new_token_ids'])} token mới · "
                        f"{seconds:.1f} giây · {stop}{note}{self.source_note(value)}",
                    )
                )
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def source_note(self, value):
        """Which Wikipedia article the model read, if any."""
        if self.grounding_error is not None:
            return " · không mở được kho Wikipedia, mô hình tự viết"
        if "grounding" not in value:
            return ""
        grounding = value["grounding"]
        if grounding["source"] is not None:
            part = "một câu của" if "sentence" in grounding["source"] else "đoạn đầu"
            return f" · dựa trên {part} bài Wikipedia «{grounding['source']['title']}»"
        shared = grounding.get("shared_name")
        if shared:
            titles = ", ".join(f"«{title}»" for title in shared["titles"])
            return (
                f" · «{shared['name']}» là tên của nhiều bài Wikipedia (như {titles}); gõ đủ tên bài để tra, "
                "mô hình tự viết"
            )
        if not grounding.get("subjects"):
            return " · không nhận ra chủ thể để tra Wikipedia, mô hình tự viết"
        return f" · không có bài Wikipedia «{grounding['subjects'][0]}», mô hình tự viết"

    @staticmethod
    def with_warning(value, message):
        """Put the out-of-domain warning, if any, before the usual status line."""
        warning = warning_text(value.get('prompt_check'))
        return f"⚠ {warning} · {message}" if warning else message

    def copy(self):
        if self.result:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.result["text"])

    def save(self):
        if self.result:
            try:
                proposed = suggested_result_path()
                path = filedialog.asksaveasfilename(
                    initialdir=str(proposed.parent),
                    initialfile=proposed.name,
                    defaultextension=".json",
                    filetypes=[("Kết quả JSON", "*.json")],
                )
                if path:
                    write_json(path, self.result)
                    self.status.set(f'Đã lưu: {path}')
            except OSError as error:
                messagebox.showerror('Không thể lưu kết quả', str(error))

    def close(self):
        self.cancel.set()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=MODEL_DIR, help="folder of installed model bundles")
    parser.add_argument("--bundle", type=Path, help="open this bundle instead of the default model")
    parser.add_argument(
        "--reference",
        type=Path,
        help=f"Wikipedia reference index read before the prompt (default {DEFAULT_INDEX}, if installed)",
    )
    parser.add_argument("--no-reference", action="store_true", help="continue the prompt alone")
    args = parser.parse_args()
    reference = None if args.no_reference else installed_reference(args.reference)
    root = tk.Tk()
    try:
        DemoApp(root, args.bundle or default_continuation_bundle(args.models), reference=reference)
        width = min(1040, root.winfo_screenwidth() - 80)
        height = min(780, root.winfo_screenheight() - 100)
        root.minsize(min(820, width), min(600, height))
        root.geometry(f'{width}x{height}')
    except (OSError, ValueError) as error:
        root.withdraw()
        messagebox.showerror("Mini-GPT", str(error))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
