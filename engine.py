"""MediaPipe CPU tracking and piecewise-affine face texture transfer."""

from pathlib import Path
import math

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'assets'
SIZES = ((640, 480), (960, 540), (1280, 720))

OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397,
        365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132,
        93, 234, 127, 162, 21, 54, 103, 67, 109)
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
INNER_LIPS = (78, 81, 13, 311, 308, 402, 14, 178)
FEATURES = (70, 105, 107, 55, 285, 336, 334, 300, 168, 6, 197, 5, 4, 1, 2,
            98, 327, 64, 294, 50, 101, 205, 280, 330, 425, 117, 346, 187, 411,
            61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91, 200, 199)
MESH = OVAL + LEFT_EYE + RIGHT_EYE + INNER_LIPS + FEATURES
cv2.setNumThreads(2)


def load_photo(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        image.thumbnail((1152, 1152), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def sample_frame(portrait, size, seconds):
    """Move the fictional still slightly to supply repeatable video frames."""
    width, height = size
    image_height = round(height * (1.07 + 0.025 * math.sin(seconds * 0.8)))
    image_width = round(portrait.shape[1] * image_height / portrait.shape[0])
    x = round((width - image_width) / 2 + width * 0.065 * math.sin(seconds * 1.15))
    y = round((height - image_height) / 2 + height * 0.012 * math.sin(seconds * 1.5))
    frame = np.full((height, width, 3), (29, 24, 18), dtype=np.uint8)
    scaled = cv2.resize(portrait, (image_width, image_height), interpolation=cv2.INTER_AREA)
    frame[:, x:x + image_width] = scaled[-y:-y + height]
    return frame


def create_tracker(video):
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=(ASSETS / 'face_landmarker.task').read_bytes()),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.55,
        min_face_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    return vision.FaceLandmarker.create_from_options(options)


def locate(tracker, frame, timestamp=None):
    height, width = frame.shape[:2]
    factor = min(1.0, 640 / width)
    small = cv2.resize(frame, None, fx=factor, fy=factor) if factor < 1 else frame
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = tracker.detect(image) if timestamp is None else tracker.detect_for_video(image, timestamp)
    if result.face_landmarks:
        return np.float32([(p.x * width, p.y * height) for p in result.face_landmarks[0]])
    return None


def polygon(points):
    return np.round(16 * points).astype(np.int32)


class SourceFace:
    def __init__(self, path):
        image = load_photo(path)
        with create_tracker(video=False) as tracker:
            points = locate(tracker, image)
        if points is None:
            raise ValueError('照片中没有检测到清晰的人脸。请选单人、正面的清晰照片。')
        height, width = image.shape[:2]
        if (np.ptp(points[list(OVAL)], axis=0).min() < 55 or
                (points[list(OVAL)].min(0) < 2).any() or
                (points[list(OVAL)].max(0) >= (width - 2, height - 2)).any()):
            raise ValueError('源照片的人脸过小或贴近边缘。请保留完整额头与下巴。')
        self.image = image
        self.points = points[list(MESH)]
        mesh = cv2.Subdiv2D((0, 0, width, height))
        for point in self.points:
            mesh.insert(tuple(map(float, point)))
        self.triangles = []
        for triangle in mesh.getTriangleList().reshape(-1, 3, 2):
            distances = ((triangle[:, None] - self.points) ** 2).sum(2)
            indices = distances.argmin(1)
            if len(set(indices)) != 3 or distances.min(1).max() > 0.25:
                continue
            original = self.points[indices]
            x, y, w, h = cv2.boundingRect(original)
            self.triangles.append((indices, original - np.float32([x, y]), image[y:y + h, x:x + w]))

    def transfer(self, frame, landmarks):
        height, width = frame.shape[:2]
        points = landmarks[list(MESH)]
        if (points.min(0) < 1).any() or (points.max(0) >= (width - 1, height - 1)).any():
            return None
        x, y, w, h = cv2.boundingRect(points)
        if min(w, h) < 40:
            return None
        points = points - np.float32([x, y])
        base = frame[y:y + h, x:x + w]
        patch = base.copy()
        for indices, original, pixels in self.triangles:
            triangle = points[indices]
            tx, ty, tw, th = cv2.boundingRect(triangle)
            relative = triangle - np.float32([tx, ty])
            matrix = cv2.getAffineTransform(original, relative)
            warped = cv2.warpAffine(pixels, matrix, (tw, th), borderMode=cv2.BORDER_REPLICATE)
            triangle_mask = np.zeros((th, tw), dtype=np.uint8)
            cv2.fillConvexPoly(triangle_mask, polygon(relative), 255, shift=4)
            cv2.copyTo(warped, triangle_mask, patch[ty:ty + th, tx:tx + tw])

        face = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(face, [polygon(points[:len(OVAL)])], 255, shift=4)
        radius = max(2, round(w * 0.035))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
        alpha = cv2.erode(face, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        delta = (np.array(cv2.mean(base, alpha)[:3]) - cv2.mean(patch, alpha)[:3])
        delta = np.clip(delta, -45, 45).astype(np.float32) * 0.78

        # Preserve the driver's eye and mouth interiors during a blink or speech.
        offset = len(OVAL)
        for feature in (LEFT_EYE, RIGHT_EYE, INNER_LIPS):
            shape = points[offset:offset + len(feature)]
            cv2.fillPoly(alpha, [polygon(shape)], 0, shift=4)
            offset += len(feature)
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(1.5, radius * 0.65)).astype(np.float32)[..., None] / 255
        mixed = base + (np.clip(patch.astype(np.float32) + delta, 0, 255) - base) * alpha
        output = frame.copy()
        output[y:y + h, x:x + w] = mixed.astype(np.uint8)
        return output
