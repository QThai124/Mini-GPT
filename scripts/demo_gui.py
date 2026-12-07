"""Native offline demo: no web server, account, API key or corpus required."""

import argparse
import math
from pathlib import Path
import queue
import re
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from evaluate.generation import GenerationConfig
from evaluate.next_token import display_token
from inference.engine import InferenceEngine
from inference.instruction import answer_question, INSTRUCTION_TASKS
from inference.prompt_check import warning_text
from inference.results import save_result, suggested_result_path
from train.common import read_json, write_json
from scripts.reference_gui import ReferenceView

# Openings in the style of the training text. Continuation models follow the
# domain they were trained on: v2/v3 mostly Wikipedia, the 6x512 model mostly news.
# Of the encyclopedic subjects only "Hà Nội" is in the evaluation set (configs/wiki-eval-v1,
# dev split). Hải Phòng, Sao Thổ, Nhà Hán, Vật lý học and Phở have articles in the v3 training split.
PROMPT_PRESETS = {
    'Bách khoa: Hà Nội là…': 'Hà Nội là',
    'Bách khoa: Sông Hồng là…': 'Sông Hồng là con sông',
    'Bách khoa: Hải Phòng là…': 'Hải Phòng là một thành phố',
    'Bách khoa: Sao Thổ là…': 'Sao Thổ là hành tinh',
    'Bách khoa: Nhà Hán là…': 'Nhà Hán là',
    'Bách khoa: Vật lý học là…': 'Vật lý học là',
    'Bách khoa: Phở là…': 'Phở là một món ăn',
    'Tin tức: Theo Sở Y tế…': 'Theo Sở Y tế Hà Nội,',
    'Tin tức: Sáng 2/12, tại TP HCM…': 'Sáng 2/12, tại TP HCM,',
    'Truyện: Ngày xửa ngày xưa…': 'Ngày xửa ngày xưa, có hai anh em',
}


def prompt_subject(prompt):
    """The subject of an encyclopedic opening: the text before the first "là", else the whole prompt."""
    text = ' '.join(prompt.split())
    return re.split(r'\s+là(?:\s|$)', text, maxsplit=1)[0].strip(' ,.:;!?')[:200]


class DemoApp:
    def __init__(self, root, model_dir, *, parent=None, course=False):
        self.root = root
        self.bundles = {p.parent.name: p.parent for p in sorted(Path(model_dir).glob("*/bundle.json"))}
        if course:
            self.bundles = {name: path for name, path in self.bundles.items()
                            if name in ('lstm-v2', 'gpt-small-v2', 'gpt-medium-v2',
                                        'gpt-large-v2', 'gpt-quality-v3')}
        if not self.bundles:
            raise FileNotFoundError(f"Không tìm thấy mô hình trong {model_dir}. Xem START_HERE.md.")
        self.engines, self.result = {}, None
        self.events = queue.Queue()
        self.cancel = threading.Event()
        root.title("Mini-GPT | Phòng thử mô hình tiếng Việt")
        root.geometry("1040x780")
        root.minsize(900, 700)
        root.configure(bg="#f4f6f9")
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TFrame", background="#f4f6f9")
        style.configure("TLabel", background="#f4f6f9", foreground="#182537", font=("Segoe UI", 11))
        style.configure("TButton", font=("Segoe UI", 11), padding=8)
        style.configure("Accent.TButton", background="#175eaa", foreground="white")
        host=parent if parent is not None else root
        header = tk.Frame(host, bg="#13283f", padx=28, pady=20)
        header.pack(fill="x")
        tk.Label(header, text="Mini-GPT", font=("Segoe UI", 25, "bold"), fg="white", bg="#13283f").pack(anchor="w")
        tk.Label(header, text="Mô hình tiếng Việt tự huấn luyện · chạy hoàn toàn trên máy của bạn",
                 font=("Segoe UI", 11), fg="#c6d7ea", bg="#13283f").pack(anchor="w", pady=(4, 0))
        body = ttk.Frame(host, padding=24)
        body.pack(fill="both", expand=True)
        bar = ttk.Frame(body)
        bar.pack(fill="x")
        ttk.Label(bar, text="Mô hình").pack(side="left", padx=(0, 10))
        preferred = next((n for n in ('gpt-instruction-v5','gpt-instruction-v4','gpt-quality-v3','gpt-large-v2') if n in self.bundles),next(iter(self.bundles)))
        self.model = tk.StringVar(value=preferred)
        self.models = ttk.Combobox(bar, textvariable=self.model, values=list(self.bundles), state="readonly", width=24)
        self.models.pack(side="left")
        self.mode = tk.StringVar(value="Ít lặp, UTF-8 hợp lệ")
        ttk.Label(bar, text="Cách sinh").pack(side="left", padx=(24, 10))
        self.decode_modes = ttk.Combobox(bar, textvariable=self.mode, values=("Ít lặp, UTF-8 hợp lệ", "Nguyên bản", "Greedy"),
                     state="readonly", width=24)
        self.decode_modes.pack(side="left")
        # Instruction models always answer greedily; remember the user's mode
        # so it comes back when a continuation model is selected again.
        self.continuation_mode = None
        self.preset = tk.StringVar(value='')
        ttk.Label(bar, text="Prompt mẫu").pack(side="left", padx=(24, 10))
        self.presets = ttk.Combobox(bar, textvariable=self.preset, values=list(PROMPT_PRESETS),
                                    state="readonly", width=28)
        self.presets.pack(side="left")
        self.presets.bind('<<ComboboxSelected>>', self.preset_selected)
        self.input_label = ttk.Label(body, text="Đoạn mở đầu", font=("Segoe UI", 12, "bold"))
        self.input_label.pack(anchor="w", pady=(20, 7))
        self.prompt = tk.Text(body, height=4, font=("Segoe UI", 12), wrap="word", padx=12, pady=10, relief="solid", bd=1)
        self.prompt.insert("1.0", "Hà Nội là")
        self.prompt.pack(fill="x")
        self.context_enabled = tk.BooleanVar(value=False)
        self.context_controls = ttk.Frame(body)
        self.context_controls.pack(fill='x', pady=(7, 0))
        self.context_toggle = ttk.Checkbutton(self.context_controls, text='Kèm đoạn văn để mô hình đọc',
            variable=self.context_enabled, command=self.toggle_context)
        self.context_toggle.pack(side='left')
        self.context_example = ttk.Button(self.context_controls, text='Ví dụ đọc đoạn', command=self.load_reading_example)
        self.context_example.pack(side='left', padx=16)
        self.next_button = ttk.Button(self.context_controls, text="Xem token tiếp theo", command=self.next_token)
        self.next_button.pack(side='right')
        # Shown only when a reference index is available; see enable_source_lookup.
        self.source_button = ttk.Button(self.context_controls, text='Đối chiếu Wikipedia', command=self.lookup_source)
        self.source_lookup = None
        self.context_box = ttk.Frame(body)
        ttk.Label(self.context_box, text='Đoạn văn bạn cung cấp (không tự tra cứu)').pack(anchor='w')
        self.context_input = tk.Text(self.context_box, height=3, font=('Segoe UI', 11),
            wrap='word', padx=8, pady=6, relief='solid', bd=1)
        self.context_input.pack(fill='x')
        controls = ttk.Frame(body)
        controls.pack(fill="x", pady=14)
        self.tokens, self.temperature, self.seed = tk.StringVar(value="48"), tk.StringVar(value="0.8"), tk.StringVar(value="42")
        self.option_entries = {}
        for label, variable, width in (("Token mới", self.tokens, 6), ("Temperature", self.temperature, 6), ("Seed", self.seed, 8)):
            ttk.Label(controls, text=label).pack(side="left", padx=(0, 8))
            entry = ttk.Entry(controls, textvariable=variable, width=width)
            entry.pack(side="left", padx=(0, 20)); self.option_entries[label] = entry
        self.sentence_stop = tk.BooleanVar(value=True)
        self.sentence_toggle = ttk.Checkbutton(controls, text="Dừng ở cuối câu", variable=self.sentence_stop)
        self.sentence_toggle.pack(side="left")
        self.start = ttk.Button(controls, text="Viết tiếp", style="Accent.TButton", command=self.generate)
        self.start.pack(side="right")
        self.stop = ttk.Button(controls, text="Dừng", command=self.cancel.set, state="disabled")
        self.stop.pack(side="right", padx=10)
        ttk.Label(body, text="Văn bản sinh", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(3, 7))
        # The next-token table opens beside the text so it costs no height.
        self.output_area = ttk.Frame(body)
        self.output = tk.Text(self.output_area, height=10, font=("Segoe UI", 12), wrap="word", padx=14, pady=12,
                              relief="solid", bd=1, bg="white", state="disabled")
        self.status = tk.StringVar(value="Sẵn sàng. Mô hình viết tiếp văn bản, không trả lời theo chỉ dẫn như chatbot.")
        status_label = ttk.Label(body, textvariable=self.status, wraplength=940, foreground="#496176")
        footer = ttk.Frame(body)
        footer.pack(side='bottom', fill="x")
        ttk.Button(footer, text="Sao chép", command=self.copy).pack(side="left")
        ttk.Button(footer, text="Lưu nhanh", command=self.quick_save).pack(side="left",padx=10)
        ttk.Button(footer, text="Lưu kết quả", command=self.save).pack(side="left", padx=10)
        ttk.Label(footer, text="Văn bản do mô hình sinh · có thể tạo thông tin sai · cần kiểm chứng",
                  foreground="#677484", font=("Segoe UI", 10)).pack(side="right")
        status_label.pack(side='bottom', anchor='w', fill='x', pady=(10, 7))
        self.distribution_box = ttk.Frame(self.output_area, padding=(14, 0, 0, 0))
        top_line = ttk.Frame(self.distribution_box)
        top_line.pack(fill='x')
        ttk.Label(top_line, text='Xác suất token tiếp theo', font=('Segoe UI', 11, 'bold')).pack(side='left')
        ttk.Button(top_line, text='Ẩn', width=5, command=self.hide_distribution).pack(side='right')
        self.distribution_title = tk.StringVar(value='')
        ttk.Label(self.distribution_box, textvariable=self.distribution_title, wraplength=370,
                  font=('Segoe UI', 9), foreground='#496176').pack(fill='x', pady=(4, 0))
        table = ttk.Frame(self.distribution_box)
        table.pack(fill='both', expand=True, pady=(6, 0))
        self.distribution = ttk.Treeview(table, columns=('rank', 'token', 'raw', 'processed'),
                                         show='headings', height=8)
        for column, heading, width, anchor in (('rank', 'Hạng', 46, 'e'), ('token', 'Token', 150, 'w'),
                                               ('raw', 'Thô T=1', 78, 'e'), ('processed', 'Sau xử lý', 82, 'e')):
            self.distribution.heading(column, text=heading)
            self.distribution.column(column, width=width, anchor=anchor, stretch=column == 'token')
        self.distribution.tag_configure('chosen', background='#e3eefa')
        self.distribution.tag_configure('removed', foreground='#8a96a3')
        scroll = ttk.Scrollbar(table, orient='vertical', command=self.distribution.yview)
        self.distribution.configure(yscrollcommand=scroll.set)
        self.distribution.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        self.output_area.pack(fill='both', expand=True)
        self.output.pack(side='left', fill='both', expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.models.bind('<<ComboboxSelected>>', self.model_changed)
        self.model_changed()
        root.after(100, self.poll)

    def model_changed(self, event=None):
        task = read_json(self.bundles[self.model.get()] / 'bundle.json').get('task')
        instruction = task in INSTRUCTION_TASKS
        self.context_toggle.configure(state='normal' if instruction else 'disabled')
        self.context_example.configure(state='normal' if instruction else 'disabled')
        if not instruction:
            self.context_enabled.set(False)
        self.toggle_context()
        self.input_label.configure(text='Câu hỏi' if instruction else 'Đoạn mở đầu')
        self.start.configure(text='Trả lời' if instruction else 'Viết tiếp')
        self.decode_modes.configure(state='disabled' if instruction else 'readonly')
        self.presets.configure(state='disabled' if instruction else 'readonly')
        self.sentence_toggle.configure(state='disabled' if instruction else 'normal')
        # Instruction answers are built from a hidden template, so the
        # distribution after the visible question would be misleading.
        self.next_button.configure(state='disabled' if instruction else 'normal')
        if instruction:
            self.hide_distribution()
        for key in ('Temperature', 'Seed'):
            self.option_entries[key].configure(state='disabled' if instruction else 'normal')
        if instruction:
            if self.continuation_mode is None:
                self.continuation_mode = self.mode.get()
            self.mode.set('Greedy')
        elif self.continuation_mode is not None:
            self.mode.set(self.continuation_mode)
            self.continuation_mode = None
        current = self.prompt.get('1.0', 'end-1c')
        if current in ('Hà Nội là', 'Hà Nội là gì?'):
            self.prompt.delete('1.0', 'end'); self.prompt.insert('1.0', 'Hà Nội là gì?' if instruction else 'Hà Nội là')
        self.tokens.set('112' if instruction else '48')
        self.status.set('Mô hình tự sinh câu trả lời từ những gì đã học; không tra cứu. Chuyên thử định nghĩa ngắn, vẫn có thể sai.' if instruction
                        else 'Sẵn sàng. Mô hình viết tiếp văn bản, chưa học làm theo câu hỏi.')
        if task == 'multitask_instruction':
            self.status.set('Bạn có thể hỏi ngắn hoặc cung cấp đoạn văn để mô hình đọc. Câu trả lời do mô hình tự sinh, vẫn có thể sai.')

    def enable_source_lookup(self, lookup):
        """Offer a button that looks up the prompt's subject in the quoted reference search."""
        self.source_lookup = lookup
        self.source_button.pack(side='right', padx=(0, 10))

    def lookup_source(self):
        subject = prompt_subject(self.prompt.get('1.0', 'end-1c'))
        if self.source_lookup is None or not subject:
            return
        self.source_lookup(subject)

    def preset_selected(self, event=None):
        text = PROMPT_PRESETS.get(self.preset.get())
        if text is not None:
            self.prompt.delete('1.0', 'end'); self.prompt.insert('1.0', text)

    def toggle_context(self):
        if self.context_enabled.get():
            self.context_box.pack(fill='x', after=self.context_controls, pady=(4, 0))
        else:
            self.context_box.pack_forget()

    def load_reading_example(self):
        self.context_enabled.set(True)
        self.toggle_context()
        self.prompt.delete('1.0', 'end')
        self.prompt.insert('1.0', 'Hà Nội là gì?')
        self.context_input.delete('1.0', 'end')
        self.context_input.insert('1.0', 'Hà Nội là thủ đô của Việt Nam. Sao Hỏa là hành tinh thứ tư tính từ Mặt Trời.')
        self.status.set('Ví dụ có sẵn trong ô nhập. Bấm Trả lời để mô hình tự sinh; bạn có thể sửa câu hỏi và đoạn văn.')

    def read_request(self):
        """Settings shared by "Viết tiếp" and "Token tiếp theo"."""
        constrained = self.mode.get() == "Ít lặp, UTF-8 hợp lệ"
        prompt, model = self.prompt.get("1.0", "end-1c"), self.model.get()
        descriptor = read_json(self.bundles[model]/'bundle.json')
        instruction = descriptor.get('task') in INSTRUCTION_TASKS
        context=descriptor['model_config'].get('context_length',128)
        supplied_context = self.context_input.get('1.0', 'end-1c') if instruction and self.context_enabled.get() else None
        if instruction:
            settings = GenerationConfig(max_new_tokens=int(self.tokens.get()), greedy=True,
                valid_utf8=True, context_length=context, seed=42)
        else:
            settings = GenerationConfig(max_new_tokens=int(self.tokens.get()), temperature=float(self.temperature.get()),
                top_k=40 if constrained else 0, top_p=0.9 if constrained else 1.0, seed=int(self.seed.get()),
                greedy=self.mode.get() == "Greedy", repetition_penalty=1.15 if constrained else 1.0,
                no_repeat_ngram_size=3 if constrained else 0, valid_utf8=constrained,context_length=context,
                heal_trailing_space=True, stop_at_sentence_end=self.sentence_stop.get())
        if settings.max_new_tokens > 256:
            raise ValueError("Chọn tối đa 256 token mới.")
        if len(prompt) > 8000:
            raise ValueError("Đoạn mở đầu dài tối đa 8000 ký tự.")
        return prompt, model, instruction, supplied_context, settings

    def begin_request(self, message):
        self.cancel.clear()
        # Keep the visible request identical to the one captured by the worker.
        controls = [self.models, self.decode_modes, self.presets, self.sentence_toggle,
                    self.context_toggle, self.context_example, self.next_button,
                    self.prompt, self.context_input, *self.option_entries.values()]
        self.request_control_states = [(control, str(control.cget('state'))) for control in controls]
        for control, _ in self.request_control_states:
            control.configure(state='disabled')
        self.start.configure(state="disabled"); self.stop.configure(state="normal")
        self.status.set(message)

    def engine(self, model):
        if model not in self.engines:
            self.engines[model]=InferenceEngine(self.bundles[model])
        return self.engines[model]

    def generate(self):
        try:
            prompt, model, instruction, supplied_context, settings = self.read_request()
        except (ValueError, TypeError, OSError, KeyError) as error:
            messagebox.showerror("Kiểm tra thiết lập", str(error)); return
        # An open next-token table follows the latest request instead of going stale.
        with_distribution = not instruction and bool(self.distribution_box.winfo_manager())
        self.begin_request("Đang nạp mô hình và sinh văn bản… Bạn có thể bấm Dừng.")
        def worker():
            try:
                begin=time.perf_counter()
                engine = self.engine(model)
                check = None if instruction else engine.check_prompt(prompt)
                distribution = engine.next_token_distribution(prompt, settings, top=10) if with_distribution else None
                result = (answer_question(engine, prompt, context=supplied_context, max_new_tokens=settings.max_new_tokens,
                            seed=settings.seed, cancel_event=self.cancel) if instruction else
                          engine.complete(prompt, settings, cancel_event=self.cancel))
                if distribution is not None:
                    result["next_token"] = distribution
                if check is not None:
                    result["prompt_check"] = check
                self.events.put(("result", result, time.perf_counter()-begin))
            except Exception as error:
                self.events.put(("error", str(error), 0))
        threading.Thread(target=worker, daemon=True).start()

    def next_token(self):
        try:
            prompt, model, instruction, _, settings = self.read_request()
            if instruction:
                raise ValueError("Chỉ xem được token tiếp theo với mô hình viết tiếp.")
        except (ValueError, TypeError, OSError, KeyError) as error:
            messagebox.showerror("Kiểm tra thiết lập", str(error)); return
        self.begin_request("Đang tính xác suất token tiếp theo…")
        def worker():
            try:
                begin=time.perf_counter()
                engine = self.engine(model)
                result = engine.next_token_distribution(prompt, settings, top=10)
                result["prompt_check"] = engine.check_prompt(prompt)
                self.events.put(("distribution", result, time.perf_counter()-begin))
            except Exception as error:
                self.events.put(("error", str(error), 0))
        threading.Thread(target=worker, daemon=True).start()

    def show_distribution(self, result):
        self.distribution.delete(*self.distribution.get_children())
        for row in result['tokens']:
            tags = ('chosen',) if row['greedy_choice'] else ('removed',) if row['processed_rank'] is None else ()
            self.distribution.insert('', 'end', tags=tags, values=(
                row['raw_rank'], display_token(row), f"{row['raw_probability']:.2%}",
                f"{row['processed_probability']:.2%}"))
        raw, processed = result['raw_entropy_nats'], result['processed_entropy_nats']
        choice = ('Greedy chọn dòng tô màu.' if result['selection'] == 'argmax'
                  else 'Mô hình lấy mẫu theo cột "Sau xử lý"; dòng tô màu cao nhất.')
        healed = (f" Đã bỏ {result['healed_ascii_spaces']} dấu cách cuối prompt; token sau phải mở đầu bằng dấu cách."
                  if result['healed_ascii_spaces'] else '')
        self.distribution_title.set(
            f"Entropy thô {raw:.2f} nat (≈ {math.exp(raw):.0f} lựa chọn), sau xử lý {processed:.2f} nat "
            f"(≈ {math.exp(processed):.0f}). Còn {result['processed_support']} token; bỏ "
            f"{result['raw_mass_removed']:.1%} xác suất thô. {choice}{healed}")
        if not self.distribution_box.winfo_manager():
            self.distribution_box.pack(side='right', fill='y', before=self.output)

    def hide_distribution(self):
        self.distribution_box.pack_forget()

    def poll(self):
        try:
            kind, value, seconds=self.events.get_nowait()
            for control, state in self.request_control_states:
                control.configure(state=state)
            self.request_control_states = []
            self.start.configure(state="normal"); self.stop.configure(state="disabled")
            if kind == "error":
                self.status.set("Không thể sinh văn bản. Kiểm tra mô hình và thiết lập.")
                messagebox.showerror("Lỗi", value)
            elif kind == "distribution":
                self.show_distribution(value)
                note = f" · dùng {value['context_tokens']} token cuối" if value['context_truncated'] else ""
                self.status.set(self.with_warning(value, f"Đã tính phân phối token tiếp theo · {seconds:.1f} giây{note}"))
            else:
                self.result=value
                if 'next_token' in value:
                    self.show_distribution(value['next_token'])
                self.output.configure(state="normal"); self.output.delete("1.0", "end")
                self.output.insert("1.0", value.get('answer', value["text"])); self.output.configure(state="disabled")
                note=f" · dùng {value['config']['context_length']} token cuối của prompt" if value["context_truncated"] else ""
                stop={'max_new_tokens':'đạt độ dài đã chọn','eos':'kết thúc văn bản','cancelled':'đã dừng',
                      'sentence_end':'hết câu',
                      'context_limit':'đã hết chỗ cho câu trả lời; hãy rút ngắn đoạn văn'}.get(value['stop'],value['stop'])
                self.status.set(self.with_warning(value, f"{len(value['new_token_ids'])} token mới · {seconds:.1f} giây · "
                                                  f"seed {value['config']['seed']} · {stop}{note}"))
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    @staticmethod
    def with_warning(value, message):
        """Put the out-of-domain warning, if any, before the usual status line."""
        warning = warning_text(value.get('prompt_check'))
        return f"⚠ {warning} · {message}" if warning else message

    def copy(self):
        if self.result:
            self.root.clipboard_clear(); self.root.clipboard_append(self.result.get('answer', self.result["text"]))

    def save(self):
        if self.result:
            try:
                proposed=suggested_result_path()
                path=filedialog.asksaveasfilename(initialdir=str(proposed.parent),initialfile=proposed.name,
                    defaultextension=".json", filetypes=[("Kết quả JSON", "*.json")])
                if path:
                    write_json(path, self.result)
                    self.status.set(f'Đã lưu: {path}')
            except OSError as error:messagebox.showerror('Không thể lưu kết quả',str(error))

    def close(self):
        self.cancel.set(); self.root.destroy()

    def quick_save(self):
        if self.result:
            try:
                path=save_result(self.result)
                self.status.set(f'Đã lưu: {path}')
            except OSError as error:messagebox.showerror('Không thể lưu kết quả',str(error))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument('--knowledge',type=Path,default=Path('artifacts/knowledge/wiki-reference-v3-alias'))
    parser.add_argument('--course', action='store_true', help='Open the language-model comparison demo for topic 9')
    args=parser.parse_args()
    root=tk.Tk()
    try:
        notebook=ttk.Notebook(root)
        generation=ttk.Frame(notebook);references=ttk.Frame(notebook)
        notebook.add(generation,text='Viết tiếp văn bản · Đề tài 9' if args.course else 'Thử mô hình tự huấn luyện')
        if not args.course:
            notebook.add(references,text='Tra cứu có nguồn')
        notebook.pack(fill='both',expand=True)
        app = DemoApp(root, args.models,parent=generation,course=args.course)
        if not args.course:
            view=ReferenceView(root,references,args.knowledge)
            if (args.knowledge/'index.json').exists():
                # Quoted Wikipedia passages beside the generated text, for checking it; nothing is generated there.
                def look_up(subject):
                    notebook.select(references); view.query.set(subject); view.search()
                app.enable_source_lookup(look_up)
        has_instruction = any(read_json(path/'bundle.json').get('task') in INSTRUCTION_TASKS for path in app.bundles.values())
        if not args.course and not has_instruction and (args.knowledge/'index.json').exists():notebook.select(references)
        root.title('Mini-GPT | Viết tiếp văn bản và so sánh mô hình' if args.course else 'Mini-GPT | Mô hình tự huấn luyện và tra cứu')
        width=min(1100,root.winfo_screenwidth()-80)
        height=min(850,root.winfo_screenheight()-100)
        root.minsize(min(900,width),min(700,height))
        root.geometry(f'{width}x{height}')
    except (OSError, ValueError) as error:
        root.withdraw(); messagebox.showerror("Mini-GPT", str(error)); root.destroy(); return
    root.mainloop()


if __name__ == "__main__":
    main()
