"""Render the silent backup video or benchmark the demonstration engine."""

from pathlib import Path
from time import perf_counter
import argparse
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine import ASSETS, SIZES, SourceFace, create_tracker, load_photo, locate, sample_frame


def benchmark(source, portrait):
    for size in SIZES:
        times, hits = [], 0
        with create_tracker(video=True) as tracker:
            for index in range(210):
                raw = sample_frame(portrait, size, index / 30)
                start = perf_counter()
                points = locate(tracker, raw, index * 33)
                output = source.transfer(raw, points) if points is not None else None
                if index >= 30:
                    times.append((perf_counter() - start) * 1000)
                    hits += output is not None
        print(f'{size[0]}x{size[1]}: {1000 / np.mean(times):.1f} frames/s, '
              f'P50 {np.median(times):.1f} ms, P95 {np.percentile(times, 95):.1f} ms, '
              f'composited {hits}/{len(times)}', flush=True)


def render(source, portrait):
    import imageio_ffmpeg

    width, height = 1280, 720
    font_dir = Path('C:/Windows/Fonts')
    heading = ImageFont.truetype(str(font_dir / 'msyhbd.ttc'), 35)
    label = ImageFont.truetype(str(font_dir / 'msyhbd.ttc'), 21)
    footer = ImageFont.truetype(str(font_dir / 'msyh.ttc'), 20)
    background = Image.new('RGB', (width, height), '#111b23')
    draw = ImageDraw.Draw(background)
    draw.text((54, 34), '实时换脸  /  演示回放', font=heading, fill='#edf6f5')
    draw.rounded_rectangle((1004, 37, 1226, 78), radius=8, fill='#28483f')
    draw.text((1115, 57), 'AI 合成 · 虚构人物', font=label, fill='#a6f6dc', anchor='mm')
    draw.line(((54, 102), (1226, 102)), fill='#3b515b', width=1)
    draw.text((330, 131), '原始画面', font=label, fill='#c4d2d7', anchor='mm')
    draw.text((950, 131), '换脸演示', font=label, fill='#a6f6dc', anchor='mm')
    draw.text((640, 684), '照片纹理随人脸关键点移动  ·  本地 CPU 处理',
              font=footer, fill='#c4d2d7', anchor='mm')
    canvas = cv2.cvtColor(np.asarray(background), cv2.COLOR_RGB2BGR)

    sink = imageio_ffmpeg.write_frames(str(ASSETS / 'backup.mp4'), (width, height), pix_fmt_in='bgr24',
                                      fps=30, codec='libx264', quality=8, macro_block_size=1,
                                      output_params=['-movflags', '+faststart'])
    sink.send(None)
    try:
        with create_tracker(video=True) as tracker:
            for index in range(360):
                seconds = index / 30
                motion = seconds + 0.25 * math.sin(seconds)
                raw = sample_frame(portrait, (552, 496), motion)
                points = locate(tracker, raw, index * 33)
                result = source.transfer(raw, points) if points is not None else None
                blend = np.clip((seconds - 2) / 0.65, 0, 1)
                mixed = raw if result is None else cv2.addWeighted(raw, 1 - blend, result, blend, 0)
                canvas[153:649, 54:606] = raw
                canvas[153:649, 674:1226] = mixed
                sink.send(np.ascontiguousarray(canvas))
    finally:
        sink.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('render', 'benchmark'))
    command = parser.parse_args().task
    source = SourceFace(ASSETS / 'source.jpg')
    portrait = load_photo(ASSETS / 'sample.jpg')
    {'render': render, 'benchmark': benchmark}[command](source, portrait)
