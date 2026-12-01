"""Native reference-search panel, with verbatim passages and clickable citations."""
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from inference.retrieval import ReferenceSearch
from inference.results import save_result, suggested_result_path
from train.common import write_json


class ReferenceView:
    def __init__(self, root, parent, index):
        self.root,self.index=root,Path(index)
        self.engine,self.result=None,None
        self.events=queue.Queue()
        frame=ttk.Frame(parent,padding=28);frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='Tra cứu có nguồn',font=('Segoe UI',24,'bold')).pack(anchor='w')
        ttk.Label(frame,text='Trích nguyên văn Wikipedia năm 2023. Không dùng mô hình để tự viết câu trả lời.',
                  wraplength=940,foreground='#496176').pack(anchor='w',pady=(7,22))
        ttk.Label(frame,text='Câu hỏi hoặc tên chủ đề',font=('Segoe UI',12,'bold')).pack(anchor='w',pady=(0,7))
        bar=ttk.Frame(frame);bar.pack(fill='x')
        self.query=tk.StringVar(value='Hà Nội')
        self.entry=ttk.Entry(bar,textvariable=self.query,font=('Segoe UI',13))
        self.entry.pack(side='left',fill='x',expand=True,padx=(0,12))
        self.entry.bind('<Return>',lambda event:self.search())
        self.button=ttk.Button(bar,text='Tra cứu',style='Accent.TButton',command=self.search)
        self.button.pack(side='right')
        self.status=tk.StringVar(value='Nhập một chủ đề để xem đoạn trích và bài nguồn. Thông tin hiện tại cần nguồn cập nhật.')
        ttk.Label(frame,textvariable=self.status,wraplength=940,foreground='#496176').pack(anchor='w',pady=15)
        pane=ttk.Frame(frame);pane.pack(fill='both',expand=True)
        self.output=tk.Text(pane,font=('Segoe UI',12),height=8,wrap='word',padx=18,pady=16,state='disabled',relief='solid',bd=1)
        scroll=ttk.Scrollbar(pane,command=self.output.yview)
        self.output.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y');self.output.pack(side='left',fill='both',expand=True)
        self.output.tag_configure('heading',font=('Segoe UI',13,'bold'),foreground='#175eaa',spacing1=15,spacing3=7)
        self.output.tag_configure('body',spacing3=12)
        self.output.tag_configure('link',foreground='#175eaa',underline=True,spacing3=18)
        footer=ttk.Frame(frame);footer.pack(fill='x',pady=(15,0))
        ttk.Button(footer,text='Sao chép',command=self.copy).pack(side='left')
        ttk.Button(footer,text='Lưu nhanh',command=self.quick_save).pack(side='left',padx=10)
        ttk.Button(footer,text='Lưu kết quả',command=self.save).pack(side='left',padx=10)
        ttk.Label(footer,text='Nguồn: người đóng góp Wikipedia tiếng Việt · CC BY-SA / GFDL',foreground='#677484',font=('Segoe UI',10)).pack(side='right')
        if not (self.index/'index.json').exists():
            self.status.set('Chưa có kho tài liệu trong bản này. Hãy dùng gói sản phẩm đầy đủ để tra cứu.')
            self.button.configure(state='disabled')
        root.after(100,self.poll)

    def search(self):
        if str(self.button['state'])=='disabled':return
        query=self.query.get().strip()
        if not query or len(query)>800:
            messagebox.showerror('Kiểm tra câu hỏi','Nhập từ 1 đến 800 ký tự.');return
        self.button.configure(state='disabled');self.entry.configure(state='disabled')
        self.status.set('Đang tìm trong kho tài liệu cục bộ…')
        def worker():
            try:
                if self.engine is None:self.engine=ReferenceSearch(self.index)
                self.events.put(('result',self.engine.search(query)))
            except Exception as error:self.events.put(('error',str(error)))
        threading.Thread(target=worker,daemon=True).start()

    def poll(self):
        try:
            kind,result=self.events.get_nowait();self.button.configure(state='normal');self.entry.configure(state='normal')
            if kind=='error':
                self.status.set('Không thể đọc kho tài liệu.');messagebox.showerror('Lỗi tra cứu',result)
            else:
                self.result=result;self.output.configure(state='normal');self.output.delete('1.0','end')
                if result['sources']:
                    for i,source in enumerate(result['sources'],1):
                        self.output.insert('end',f"[{i}] {source['title']}\n",'heading')
                        self.output.insert('end',source['excerpt']+'\n','body')
                        tag=f'source-{i}'
                        self.output.insert('end',source['url']+'\n',('link',tag))
                        self.output.tag_bind(tag,'<Button-1>',lambda event,url=source['url']:webbrowser.open(url))
                    self.status.set(f"Tìm thấy {len(result['sources'])} bài nguồn. Các đoạn bên dưới là trích dẫn, không phải câu trả lời do mô hình tạo.")
                else:
                    self.output.insert('end',result['text']);self.status.set('Không tự suy đoán khi thiếu nguồn phù hợp.')
                self.output.configure(state='disabled')
        except queue.Empty:pass
        self.root.after(100,self.poll)

    def copy(self):
        if self.result:self.root.clipboard_clear();self.root.clipboard_append(self.result['text'])

    def save(self):
        if self.result:
            try:
                proposed=suggested_result_path(kind='reference')
                name=filedialog.asksaveasfilename(initialdir=str(proposed.parent),initialfile=proposed.name,
                    defaultextension='.json',filetypes=[('Kết quả JSON','*.json')])
                if name:
                    write_json(name,self.result)
                    self.status.set(f'Đã lưu: {name}')
            except OSError as error:messagebox.showerror('Không thể lưu kết quả',str(error))

    def quick_save(self):
        if self.result:
            try:
                path=save_result(self.result,kind='reference')
                self.status.set(f'Đã lưu: {path}')
            except OSError as error:messagebox.showerror('Không thể lưu kết quả',str(error))
