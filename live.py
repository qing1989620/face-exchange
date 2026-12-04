"""Start the camera with a repeatable, local portrait selection."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import tkinter as tk
from tkinter import messagebox, ttk

import cv2

from app import App, DEFAULT_SOURCE
from engine import ASSETS, ROOT, SourceFace, create_tracker, load_photo, locate, sample_frame


DEFAULT_PROFILE = '内置虚构人物'
IMAGE_FORMATS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
WEIGHTS = ROOT / 'models'
MODEL_FILES = ('inswapper_128_fp16.onnx', 'arcface_w600k_r50.onnx')


def local_portraits():
    profiles = {DEFAULT_PROFILE: [DEFAULT_SOURCE]}
    directory = ROOT / 'portraits'
    if not directory.is_dir():
        return profiles
    for folder in sorted(directory.iterdir()):
        if not folder.is_dir() or folder.name.startswith('.') or folder.name in profiles:
            continue
        photos = sorted(file for file in folder.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_FORMATS)
        if photos:
            profiles[folder.name] = photos
    return profiles


def build_neural_source(fallback, photos):
    from neural_face import NeuralFace
    return NeuralFace(fallback, WEIGHTS, photos)


class LiveApp(App):
    def __init__(self, window, profile):
        self.profiles = local_portraits()
        if profile not in self.profiles:
            raise ValueError(f'找不到本地人像「{profile}」。')
        references = self.profiles[profile]
        super().__init__(window, source=SourceFace(references[0]), source_name=profile, auto_swap=True)
        self.profile_name = profile
        self.pending_gpu = None
        self.executor = None
        self.profile_picker = ttk.Combobox(self.controls, values=tuple(self.profiles), state='readonly',
                                           postcommand=self.refresh_profiles)
        self.profile_picker.set(profile)
        self.profile_picker.pack(fill='x', pady=(2, 4), before=self.reset_button)
        self.reset_button.pack_forget()
        self.profile_picker.bind('<<ComboboxSelected>>', self.select_profile)
        window.title('Face Exchange · 本机实时换脸')
        self.update_source(references, profile)
        window.after(150, lambda: self.start('camera'))

    def refresh_profiles(self):
        self.profiles = local_portraits()
        self.profile_picker.configure(values=tuple(self.profiles))

    def select_profile(self, _event):
        name = self.profile_picker.get()
        references = self.profiles.get(name)
        if references and self.activate(references, name):
            self.window.focus_set()
        else:
            self.profile_picker.set(self.profile_name)

    def set_source(self, path, name):
        if self.activate([path], name):
            self.profile_picker.set('')
            return True
        return False

    def activate(self, references, name):
        if not super().set_source(references[0], name):
            return False
        self.update_source(references, name)
        return True

    def update_source(self, references, name):
        self.profile_name = name
        self.swap_label = f'AI 合成 · {name[:24]}'
        self.subtitle.configure(text='本机实时换脸  /  CPU 合成')
        if self.pending_gpu is not None:
            self.pending_gpu.cancel()
            self.pending_gpu = None
        if all((WEIGHTS / filename).is_file() for filename in MODEL_FILES):
            if self.executor is None:
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='face-exchange-cuda')
            task = self.executor.submit(build_neural_source, self.source, references)
            self.pending_gpu = task
            self.window.after(100, self.finish_gpu, task)

    def finish_gpu(self, task):
        if task is not self.pending_gpu:
            return
        if not task.done():
            self.window.after(100, self.finish_gpu, task)
            return
        self.pending_gpu = None
        try:
            source = task.result()
        except Exception:
            self.subtitle.configure(text='本机实时换脸  /  CUDA 不可用，使用 CPU')
            return
        self.source = source
        if self.feed:
            self.feed.source = source
        self.subtitle.configure(text='本机实时换脸  /  CUDA 神经换脸')

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
        super().close()


def check(profile):
    profiles = local_portraits()
    refs = profiles[profile]
    source = SourceFace(refs[0])
    raw = sample_frame(load_photo(ASSETS / 'sample.jpg'), (640, 480), 0)
    with create_tracker(video=True) as tracker:
        points = locate(tracker, raw, 1)
    if points is None:
        raise RuntimeError('Could not track the built-in rehearsal image.')
    result = source.transfer(raw, points)
    if result is None or not (result != raw).any():
        raise RuntimeError('Face transfer failed on the built-in rehearsal image.')
    working_dir = os.getcwd()
    try:
        os.chdir(ASSETS)
        video = cv2.VideoCapture('backup.mp4')
        try:
            if not video.read()[0]:
                raise RuntimeError('Could not decode the backup video.')
        finally:
            video.release()
    finally:
        os.chdir(working_dir)
    print('OK: face tracking, portrait transfer and backup video.', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--profile', default=DEFAULT_PROFILE, help='Name of a local portrait folder.')
    parser.add_argument('--check', action='store_true', help='Verify the installation without opening the camera.')
    args = parser.parse_args()
    if args.check:
        check(args.profile)
        return
    if os.name == 'nt':
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    os.chdir(ASSETS)
    window = tk.Tk()
    try:
        LiveApp(window, args.profile)
    except Exception as exc:
        window.withdraw()
        messagebox.showerror('预览启动失败', str(exc), parent=window)
        window.destroy()
        return 1
    window.mainloop()


if __name__ == '__main__':
    raise SystemExit(main())
