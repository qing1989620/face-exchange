"""Optional local INSwapper ONNX backend. The live pipeline still tracks on CPU."""

from pathlib import Path
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from engine import OVAL, create_tracker, load_photo, locate, polygon


RECOGNITION_TEMPLATE = np.float32([[38.2946, 51.6963], [73.5318, 51.5014],
                                  [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]) / 112
SWAP_TEMPLATE = RECOGNITION_TEMPLATE * (112 / 128) + np.float32([8 / 128, 0])


def crop_face(image, points, template, size):
    anchors = np.float32([(points[33] + points[133]) / 2, (points[362] + points[263]) / 2,
                          points[1], points[61], points[291]])
    affine, _ = cv2.estimateAffinePartial2D(anchors, template * size, method=cv2.LMEDS)
    if affine is None:
        return None, None
    crop = cv2.warpAffine(image, affine, (size, size), borderMode=cv2.BORDER_REPLICATE)
    blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (size, size), (127.5,) * 3, swapRB=True)
    return blob, affine


def session(model, providers):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    return ort.InferenceSession(str(model), options, providers=providers)


class NeuralFace:
    backend = 'CUDA 神经换脸'

    def __init__(self, fallback, weights, photos):
        self.fallback = fallback
        self.image = fallback.image
        self.preferred = None
        torch_runtime = Path(sys.base_prefix) / 'Lib' / 'site-packages' / 'torch' / 'lib'
        if torch_runtime.is_dir():
            ort.preload_dlls(directory=str(torch_runtime))
        else:
            ort.preload_dlls(directory=None)
        providers = [('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'HEURISTIC'}), 'CPUExecutionProvider']
        model = weights / 'inswapper_128_fp16.onnx'
        self.preferred = session(model, providers)
        if self.preferred.get_providers()[0] != 'CUDAExecutionProvider':
            raise RuntimeError('CUDA 神经换脸未能启用。')

        recognizer = session(weights / 'arcface_w600k_r50.onnx', ['CPUExecutionProvider'])
        embeddings = []
        with create_tracker(video=False) as tracker:
            for photo in photos:
                image = load_photo(photo)
                points = locate(tracker, image)
                if points is not None:
                    blob, _ = crop_face(image, points, RECOGNITION_TEMPLATE, 112)
                    if blob is not None:
                        embedding = recognizer.run(None, {recognizer.get_inputs()[0].name: blob})[0]
                        embeddings.append(embedding)
        if not embeddings:
            raise RuntimeError('参考照片未检测到人脸。')
        graph = onnx.load(model, load_external_data=False).graph
        # The 512x512 identity projection is part of the INSwapper checkpoint.
        projection = next(weight for weight in reversed(graph.initializer) if list(weight.dims) == [512, 512])
        matrix = onnx.numpy_helper.to_array(projection).astype(np.float32)
        combined = np.mean(embeddings, axis=0)
        combined /= np.linalg.norm(combined)
        input_types = {item.name: item.type for item in self.preferred.get_inputs()}
        self.input_dtype = np.float16 if input_types.get('target') == 'tensor(float16)' else np.float32
        identity_type = np.float16 if input_types.get('source') == 'tensor(float16)' else np.float32
        self.identity = (combined @ matrix).astype(identity_type).reshape(1, -1)
        warmup = self.infer(np.zeros((1, 3, 128, 128), dtype=np.float32))
        if not np.isfinite(warmup).all():
            raise RuntimeError('神经换脸模型预热结果无效。')

    def infer(self, blob):
        target = (blob * 0.5 + 0.5).astype(self.input_dtype, copy=False)
        return self.preferred.run(None, {'source': self.identity, 'target': target})[0][0]

    def transfer(self, frame, points):
        if self.preferred is None:
            return self.fallback.transfer(frame, points)
        height, width = frame.shape[:2]
        outline = points[list(OVAL)]
        if (outline.min(0) < 1).any() or (outline.max(0) >= (width - 1, height - 1)).any():
            return None
        x, y, w, h = cv2.boundingRect(outline)
        if min(w, h) < 45:
            return None
        crop, affine = crop_face(frame, points, SWAP_TEMPLATE, 128)
        if crop is None:
            return None
        try:
            predicted = self.infer(crop)
        except ort.capi.onnxruntime_pybind11_state.Fail:
            self.preferred = None
            self.backend = 'CPU 合成'
            return self.fallback.transfer(frame, points)
        predicted = np.clip(predicted[::-1].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
        inverse = cv2.invertAffineTransform(affine)
        inverse[:, 2] -= (x, y)
        overlay = cv2.warpAffine(predicted, inverse, (w, h), borderMode=cv2.BORDER_REPLICATE)
        radius = max(2, round(w * 0.038))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon(outline - (x, y))], 255, shift=4)
        mask = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        # Fade both at the face edge and at the generated crop boundary.
        valid = cv2.warpAffine(np.full((122, 122), 255, dtype=np.uint8),
                              inverse @ np.float64([[1, 0, 3], [0, 1, 3], [0, 0, 1]]), (w, h))
        mask = cv2.min(mask, valid)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.5, radius * 0.6))[..., None].astype(np.float32) / 255
        result = frame.copy()
        base = frame[y:y + h, x:x + w]
        result[y:y + h, x:x + w] = base + (overlay.astype(np.float32) - base) * mask
        return result
