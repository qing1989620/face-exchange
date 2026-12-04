"""Offline Windows presentation controls for the face-transfer demonstration."""

from collections import deque
import ctypes
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk
import cv2

from engine import ASSETS, SIZES, SourceFace, create_tracker, load_photo, locate, sample_frame


BG, PANEL, STAGE = '#101820', '#17232c', '#0b1117'
FG, MUTED, ACCENT, BORDER = '#f1f7f7', '#a2b6bc', '#90f0d5', '#2b404b'
FONT, MONO = 'Microsoft YaHei UI', 'Consolas'
DEFAULT_SOURCE = ASSETS / 'source.jpg'


def open_camera(index, size):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            capture.set(cv2.CAP_PROP_FPS, 30)
            if capture.read()[0]:
                return capture
        capture.release()
    raise RuntimeError(f'摄像头 #{index} 无法读取。请检查权限或占用，也可选择样片彩排。')


@dataclass(frozen=True)
class Preview:
    image: object
    state: str
    fps: float = 0
    milliseconds: float = 0


class Feed(Thread):
    def __init__(self, app, mode):
        super().__init__(daemon=True)
        self.mode = mode
        self.size = SIZES[app.size.current()]
        self.index = int(app.camera.get())
        self.source = app.source
        self.swap = app.swap
        self.halt = Event()
        self.frames = Queue(maxsize=1)
        self.error = ''

    def publish(self, frame):
        try:
            self.frames.put_nowait(frame)
        except Full:
            try:
                self.frames.get_nowait()
            except Empty:
                pass
            self.frames.put_nowait(frame)

    def run(self):
        capture = None
        try:
            if self.mode == 'backup':
                # OpenCV on Windows accepts relative ASCII paths even from a Unicode directory.
                capture = cv2.VideoCapture('backup.mp4')
                if not capture.isOpened():
                    raise RuntimeError('备用视频无法打开。可以用系统播放器直接打开 backup.mp4。')
                interval = 1 / (capture.get(cv2.CAP_PROP_FPS) or 30)
                due = perf_counter()
                while not self.halt.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        if capture.get(cv2.CAP_PROP_POS_FRAMES) < 1:
                            raise RuntimeError('备用视频无法解码。')
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    self.publish(Preview(frame, '备用视频 · 预渲染'))
                    due = max(due + interval, perf_counter())
                    self.halt.wait(max(0, due - perf_counter()))
                return

            if self.mode == 'camera':
                capture = open_camera(self.index, self.size)
                portrait = None
            else:
                portrait = load_photo(ASSETS / 'sample.jpg')
            with create_tracker(video=True) as tracker:
                start = last = perf_counter()
                due = start
                timestamps = deque(maxlen=31)
                last_timestamp = -1
                strength = 0.0
                misses = 0
                had_capture = False
                while not self.halt.is_set():
                    if capture is None:
                        raw = sample_frame(portrait, self.size, perf_counter() - start)
                    else:
                        ok, raw = capture.read()
                        if not ok:
                            misses += 1
                            if misses >= 15:
                                raise RuntimeError('摄像头画面中断。请重新打开摄像头，或按 B 播放备用视频。')
                            if had_capture:
                                self.publish(Preview(None, '摄像头画面中断'))
                                had_capture = False
                            self.halt.wait(0.03)
                            continue
                        had_capture = True
                        misses = 0
                        raw = cv2.flip(raw, 1)
                        if raw.shape[1] > self.size[0] or raw.shape[0] > self.size[1]:
                            ratio = min(self.size[0] / raw.shape[1], self.size[1] / raw.shape[0])
                            raw = cv2.resize(raw, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)

                    begin = perf_counter()
                    elapsed = begin - last
                    last = begin
                    change = min(elapsed / 0.42, 1)
                    strength = min(1.0, strength + change) if self.swap else max(0.0, strength - change)
                    timestamp = max(last_timestamp + 1, int((begin - start) * 1000))
                    last_timestamp = timestamp
                    points = locate(tracker, raw, timestamp)
                    output, state = raw, '原画'
                    if strength and points is not None:
                        combined = self.source.transfer(raw, points)
                        if combined is not None:
                            output = cv2.addWeighted(raw, 1 - strength, combined, strength, 0)
                            state = 'AI 换脸演示'
                        else:
                            state = '请保持完整正脸入镜'
                    elif self.swap and points is None:
                        state = '等待清晰正脸'
                    end = perf_counter()
                    timestamps.append(end)
                    time_span = end - timestamps[0]
                    fps = (len(timestamps) - 1) / time_span if time_span else 0
                    self.publish(Preview(output, state, fps, (end - begin) * 1000))
                    if capture is None:
                        due = max(due + 1 / 30, end)
                        self.halt.wait(max(0, due - perf_counter()))
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            if capture is not None:
                capture.release()


class App:
    def __init__(self, window, *, source=None, source_name='内置虚构人物',
                 swap_label='AI 换脸演示', auto_swap=False):
        self.window = window
        self.feed = None
        self.retired = []
        self.pending = None
        self.full = False
        self.swap = False
        self.preview = None
        self.photo = None
        self.mode = 'idle'
        self.source = source if source is not None else SourceFace(DEFAULT_SOURCE)
        self.swap_label = swap_label
        self.auto_swap = auto_swap
        window.title('实时换脸 · 讲座控制台')
        screen_w, screen_h = window.winfo_screenwidth(), window.winfo_screenheight()
        width, height = min(1280, screen_w - 48), min(800, screen_h - 92)
        window.geometry(f'{width}x{height}+{max(0, (screen_w - width) // 2)}+{max(0, (screen_h - height) // 3)}')
        window.minsize(830, 580)
        window.configure(bg=BG)
        window.protocol('WM_DELETE_WINDOW', self.close)

        self.header = tk.Frame(window, bg=BG, padx=28, pady=18)
        self.header.pack(fill='x')
        self.label(self.header, '实时换脸', size=23, bold=True, bg=BG).pack(anchor='w')
        self.subtitle = self.label(self.header, '讲座控制台  /  本地 CPU 处理', color=ACCENT, size=10, bg=BG)
        self.subtitle.pack(anchor='w')
        self.body = tk.Frame(window, bg=BG)
        self.body.pack(fill='both', expand=True, padx=28)
        self.stage = tk.Canvas(self.body, bg=STAGE, highlightthickness=1, highlightbackground=BORDER)
        self.stage.pack(side='left', fill='both', expand=True)
        self.stage.bind('<Configure>', lambda _: self.draw())
        self.controls = tk.Frame(self.body, bg=PANEL, width=252, padx=16, pady=13)
        self.controls.pack(side='right', fill='y', padx=(18, 0))
        self.controls.pack_propagate(False)

        self.label(self.controls, '画面输入', bold=True).pack(anchor='w', pady=(0, 5))
        self.camera_button = self.button('打开摄像头    C', lambda: self.start('camera'))
        self.sample_button = self.button('样片彩排          R', lambda: self.start('sample'))
        settings = tk.Frame(self.controls, bg=PANEL)
        settings.pack(fill='x', pady=(3, 8))
        self.label(settings, '编号 / 分辨率', color=MUTED, size=8).pack(anchor='w')
        self.camera = ttk.Combobox(settings, values=['0', '1', '2', '3', '4'], width=3, state='readonly')
        self.camera.current(0)
        self.camera.pack(side='left')
        self.size = ttk.Combobox(settings, values=[f'{w} × {h}' for w, h in SIZES], width=12, state='readonly')
        self.size.current(0)
        self.size.pack(side='right')
        for selector in (self.camera, self.size):
            selector.bind('<<ComboboxSelected>>', lambda _: self.window.focus_set())

        self.label(self.controls, '换脸素材', bold=True).pack(anchor='w', pady=(6, 3))
        profile = tk.Frame(self.controls, bg=PANEL)
        profile.pack(fill='x', pady=(0, 5))
        self.portrait = self.label(profile, '')
        self.portrait.pack(side='left')
        self.source_text = self.label(profile, '', color=MUTED, size=10, wraplength=140)
        self.source_text.pack(side='left', padx=8)
        self.show_source(source_name)
        self.source_button = self.button('选择已授权照片', self.choose_source)
        self.reset_button = self.button('恢复内置素材', self.reset_source)

        self.label(self.controls, '现场操作', bold=True).pack(anchor='w', pady=(6, 3))
        self.swap_button = self.button('开启换脸     Space', self.toggle_swap, primary=True)
        self.backup_button = self.button('备用视频          B', lambda: self.start('backup'))
        self.button('全屏投影        F11', self.toggle_full)
        self.button('停止画面      Esc', self.escape)

        self.footer = tk.Frame(window, bg=BG, padx=28, pady=11)
        self.footer.pack(fill='x')
        self.status = self.label(self.footer, '就绪 · 选择样片彩排或摄像头', bg=BG, color=FG, size=10)
        self.status.pack(side='left')
        self.metrics = self.label(self.footer, '', bg=BG, color=ACCENT, size=10, font=MONO)
        self.metrics.pack(side='right')
        for key, action in [('c', lambda: self.start('camera')), ('r', lambda: self.start('sample')),
                            ('b', lambda: self.start('backup')), ('space', self.toggle_swap),
                            ('F11', self.toggle_full), ('Escape', self.escape)]:
            window.bind(f'<{key}>', lambda _, cmd=action: (cmd(), 'break')[1])
        window.bind('<Configure>', self.resize_controls, add='+')
        window.after(12, self.poll)

    @staticmethod
    def label(parent, value, bg=PANEL, color=FG, size=10, bold=False, font=FONT, **kwargs):
        return tk.Label(parent, text=value, bg=bg, fg=color, font=(font, size, 'bold' if bold else 'normal'), **kwargs)

    def button(self, value, action, primary=False):
        button = tk.Button(self.controls, text=value, command=action, anchor='w', cursor='hand2',
                           bg=ACCENT if primary else '#233743', fg=STAGE if primary else FG,
                           activebackground='#b7fbe9' if primary else '#34515f',
                           activeforeground=STAGE if primary else FG, disabledforeground='#9aafb3',
                           borderwidth=0, padx=9, pady=2, font=(FONT, 10, 'bold' if primary else 'normal'))
        button.pack(fill='x', pady=2)
        return button

    def resize_controls(self, event):
        if event.widget == self.window and not self.full:
            self.controls.configure(pady=7 if event.height < 670 else 13)

    def show_source(self, name):
        image = Image.fromarray(cv2.cvtColor(self.source.image, cv2.COLOR_BGR2RGB))
        self.source_thumb = ImageTk.PhotoImage(image.resize((42, 52), Image.Resampling.LANCZOS))
        self.portrait.configure(image=self.source_thumb)
        self.source_text.configure(text=name[:25])

    def choose_source(self):
        path = filedialog.askopenfilename(title='选择已授权的正面单人照片',
                                         filetypes=[('图片', '*.jpg *.jpeg *.png *.webp *.bmp')])
        if path and messagebox.askokcancel('素材确认', '请确认照片人物已同意本次换脸和现场展示。'):
            self.set_source(Path(path), Path(path).stem)

    def reset_source(self):
        self.set_source(DEFAULT_SOURCE, '内置虚构人物')

    def set_source(self, path, name):
        try:
            candidate = SourceFace(path)
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            messagebox.showerror('无法载入照片', str(exc))
            return False
        self.source = candidate
        if self.feed:
            self.feed.source = candidate
        self.show_source(name)
        self.swap_label = 'AI 换脸演示'
        return True

    def start(self, mode):
        self.window.focus_set()
        if (self.feed and self.feed.mode == mode and self.feed.is_alive()
                and self.feed.size == SIZES[self.size.current()] and self.feed.index == int(self.camera.get())):
            return
        self.stop()
        self.pending = mode
        self.status.configure(text='正在准备画面…')
        self.draw()

    def stop(self):
        if self.feed:
            self.feed.halt.set()
            self.retired.append(self.feed)
            self.feed = None
        self.pending = None
        self.mode = 'idle'
        self.preview = None
        self.swap = False
        self.swap_button.configure(text='开启换脸     Space')
        self.status.configure(text='就绪 · 选择样片彩排或摄像头')
        self.metrics.configure(text='')
        self.draw()

    def toggle_swap(self):
        if self.mode not in ('sample', 'camera') or self.feed is None:
            return
        self.swap = not self.swap
        self.feed.swap = self.swap
        self.swap_button.configure(text=('恢复原画' if self.swap else '开启换脸') + '     Space')
        self.window.focus_set()

    def escape(self):
        if self.full:
            self.toggle_full()
        else:
            self.stop()
        self.window.focus_set()

    def toggle_full(self):
        self.full = not self.full
        if self.full:
            self.header.pack_forget()
            self.controls.pack_forget()
            self.footer.pack_forget()
            self.body.pack_configure(padx=0)
            self.stage.configure(highlightthickness=0)
        else:
            self.header.pack(fill='x', before=self.body)
            self.body.pack_configure(padx=28)
            self.controls.pack(side='right', fill='y', padx=(18, 0))
            self.footer.pack(fill='x')
            self.stage.configure(highlightthickness=1)
        self.window.attributes('-fullscreen', self.full)
        self.window.focus_set()

    def draw(self):
        canvas = self.stage
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if w < 2 or h < 2:
            return
        canvas.delete('all')
        if self.preview is not None and self.preview.image is not None:
            frame = self.preview.image
            height, width = frame.shape[:2]
            scale = min(w / width, h / height)
            picture = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                 interpolation=cv2.INTER_LINEAR)
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)))
            canvas.create_image(w // 2, h // 2, image=self.photo)
            if self.mode != 'backup':
                x = max(15, (w - self.photo.width()) / 2 + 15)
                y = max(15, (h - self.photo.height()) / 2 + 15)
                text = self.swap_label if self.preview.state == 'AI 换脸演示' else self.preview.state
                if self.mode == 'sample':
                    text = '虚构样片  /  ' + text
                item = canvas.create_text(x + 12, y + 9, text=text, anchor='nw', fill=ACCENT,
                                          font=(FONT, 15 if self.full else 11, 'bold'))
                left, top, right, bottom = canvas.bbox(item)
                plate = canvas.create_rectangle(left - 10, top - 7, right + 10, bottom + 7, fill=STAGE, outline=BORDER)
                canvas.tag_lower(plate, item)
            return
        canvas.create_line(w * 0.1, h * 0.3, w * 0.9, h * 0.3, fill=BORDER)
        canvas.create_line(w * 0.1, h * 0.7, w * 0.9, h * 0.7, fill=BORDER)
        title, detail = '准备演示', 'C  摄像头      R  样片彩排      B  备用视频'
        if self.pending or self.feed:
            title, detail = '正在准备画面', 'B  播放备用视频'
        if self.preview is not None:
            title, detail = self.preview.state, 'B  播放备用视频'
        canvas.create_text(w / 2, h * 0.46, text=title, fill=FG, font=(FONT, 24, 'bold'), width=w - 35)
        canvas.create_text(w / 2, h * 0.56, text=detail, fill=MUTED, font=(FONT, 11), width=w - 25)

    def poll(self):
        self.retired = [feed for feed in self.retired if feed.is_alive()]
        camera_busy = any(feed.mode == 'camera' for feed in self.retired)
        if self.pending and (self.pending != 'camera' or not camera_busy):
            self.mode, self.pending = self.pending, None
            if self.auto_swap and self.mode in ('camera', 'sample'):
                self.swap = True
                self.swap_button.configure(text='恢复原画     Space')
            self.feed = Feed(self, self.mode)
            self.feed.start()
        if self.feed:
            try:
                self.preview = self.feed.frames.get_nowait()
            except Empty:
                pass
            else:
                names = {'sample': '样片彩排', 'camera': '实体摄像头', 'backup': '备用视频'}
                self.status.configure(text=f'{names[self.mode]} · {self.preview.state}')
                self.metrics.configure(text=(f'{self.preview.fps:4.1f} FPS    处理 {self.preview.milliseconds:.1f} ms'
                                             if self.preview.fps else ''))
                self.draw()
            if not self.feed.is_alive() and self.feed.error:
                error = self.feed.error
                self.stop()
                self.status.configure(text=error)
                self.preview = Preview(None, '画面无法启动')
                self.draw()
        self.window.after(12, self.poll)

    def close(self):
        if self.feed:
            self.feed.halt.set()
        self.window.destroy()


def main():
    if os.name == 'nt':
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    os.chdir(ASSETS)
    window = tk.Tk()
    try:
        App(window)
    except Exception as exc:
        window.withdraw()
        messagebox.showerror('讲座 Demo 启动失败', str(exc), parent=window)
        window.destroy()
        return
    window.mainloop()


if __name__ == '__main__':
    main()
