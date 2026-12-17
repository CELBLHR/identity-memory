# -*- coding: utf-8 -*-
"""身份通道：SCRFD 检测 + ArcFace 编码。

- 检测：det_10g.onnx（512 维模型包里那个），输出框 + 5 个关键点；
- 编码：w600k_r50.onnx，按 5 点对齐到 112×112，输出 512 维归一化向量；
- 模型不在时退回 Haar + 16×16 占位，保证服务起得来。

约定：对话层永远拿不到 embedding，也拿不到原图。
"""
import logging
import math
import os

import cv2
import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.environ.get("IDMEM_MODELS") or os.path.join(BASE, "models")

DETECTOR_MODEL = os.path.join(MODEL_DIR, "det_10g.onnx")
ENCODER_MODEL = os.path.join(MODEL_DIR, "w600k_r50.onnx")

DETECTOR_VERSION = "scrfd-det10g"
ENCODER_VERSION = "arcface-w600k-r50"

DET_SIZE = 640
DET_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
MIN_AREA_RATIO = 0.005
MATCH_THRESHOLD = 0.4   # 低于这个分数不叫候选，叫「没认出来」

# ArcFace 的 112×112 模板五点（左眼、右眼、鼻尖、左嘴角、右嘴角）
ARCFACE_TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

logger = logging.getLogger("idmem.identity")

_det_session = None
_enc_session = None
_cascade = None


def models_available():
    return os.path.exists(DETECTOR_MODEL) and os.path.exists(ENCODER_MODEL)


def _load():
    global _det_session, _enc_session
    if _det_session is not None:
        return
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    _det_session = ort.InferenceSession(
        DETECTOR_MODEL, sess_options=options, providers=["CPUExecutionProvider"])
    _enc_session = ort.InferenceSession(
        ENCODER_MODEL, sess_options=options, providers=["CPUExecutionProvider"])


def _distance2bbox(points, distance):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points, distance):
    preds = []
    for index in range(0, distance.shape[1], 2):
        preds.append(points[:, 0] + distance[:, index])
        preds.append(points[:, 1] + distance[:, index + 1])
    return np.stack(preds, axis=-1)


def _detect_scrfd(image):
    _load()
    rgb = np.asarray(image.convert("RGB"))
    bgr = rgb[:, :, ::-1].astype(np.uint8)
    height, width = bgr.shape[:2]

    ratio = height / width
    if ratio > 1:
        new_h, new_w = DET_SIZE, int(DET_SIZE / ratio)
    else:
        new_h, new_w = int(DET_SIZE * ratio), DET_SIZE
    resized = cv2.resize(bgr, (new_w, new_h))
    canvas = np.zeros((DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resized

    blob = (canvas.astype(np.float32) - 127.5) / 128.0
    blob = blob.transpose(2, 0, 1)[None]
    outputs = _det_session.run(None, {_det_session.get_inputs()[0].name: blob})

    scores_list, boxes_list, kps_list = [], [], []
    strides = (8, 16, 32)
    anchors = 2
    for level, stride in enumerate(strides):
        scores = outputs[level]
        bbox_preds = outputs[level + 3] * stride
        kps_preds = outputs[level + 6] * stride

        fm_h = DET_SIZE // stride
        fm_w = DET_SIZE // stride
        centers = np.stack(np.mgrid[:fm_h, :fm_w][::-1], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape((-1, 2))
        centers = np.stack([centers] * anchors, axis=1).reshape((-1, 2))

        keep = np.where(scores[:, 0] > DET_THRESHOLD)[0]
        if keep.size == 0:
            continue
        scores_list.append(scores[keep, 0])
        boxes_list.append(_distance2bbox(centers[keep], bbox_preds[keep]))
        kps_list.append(_distance2kps(centers[keep], kps_preds[keep]).reshape(-1, 5, 2))

    if not scores_list:
        return []

    scores = np.concatenate(scores_list)
    boxes = np.concatenate(boxes_list)
    keypoints = np.concatenate(kps_list)

    scale = new_h / height
    boxes /= scale
    keypoints /= scale

    boxes[:, 0] = np.clip(boxes[:, 0], 0, width)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, height)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, width)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, height)

    nms_input = [
        [float(boxes[i, 0]), float(boxes[i, 1]),
         float(boxes[i, 2] - boxes[i, 0]), float(boxes[i, 3] - boxes[i, 1])]
        for i in range(len(boxes))
    ]
    keep = cv2.dnn.NMSBoxes(nms_input, scores.tolist(), DET_THRESHOLD, NMS_THRESHOLD)
    if len(keep) == 0:
        return []
    keep = np.array(keep).reshape(-1)

    results = []
    for index in keep:
        x1, y1, x2, y2 = boxes[index]
        w, h = x2 - x1, y2 - y1
        if w * h < MIN_AREA_RATIO * width * height:
            continue
        results.append({
            "x": int(x1), "y": int(y1), "w": int(w), "h": int(h),
            "score": round(float(scores[index]), 3),
            "kps": [[round(float(px), 1), round(float(py), 1)] for px, py in keypoints[index]],
        })

    results.sort(key=lambda item: item["w"] * item["h"], reverse=True)
    return results


def _cascade_session():
    global _cascade
    if _cascade is None:
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        _cascade = cv2.CascadeClassifier(path)
    return _cascade


def _detect_haar(image):
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    height, width = gray.shape
    faces, _, weights = _cascade_session().detectMultiScale3(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40), outputRejectLevels=True)
    boxes = []
    for (x, y, w, h), weight in zip(faces, weights):
        if w * h < 0.02 * width * height or float(weight) < 2.0:
            continue
        boxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h),
                      "score": round(float(weight), 2)})
    boxes.sort(key=lambda item: item["w"] * item["h"], reverse=True)
    return boxes


def detect_faces(image):
    if models_available():
        try:
            return _detect_scrfd(image)
        except Exception as exc:  # 模型坏了也不要挡住上传
            logger.warning("SCRFD 失败，退回 Haar：%s", exc)
    return _detect_haar(image)


def _align(image, box):
    bgr = np.asarray(image.convert("RGB"))[:, :, ::-1]
    kps = box.get("kps")
    if not kps:
        # 没有关键点时按框裁一个方形（质量差，仅兜底）
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        crop = bgr[max(0, y):y + h, max(0, x):x + w]
        return cv2.resize(crop, (112, 112))
    matrix, _ = cv2.estimateAffinePartial2D(
        np.array(kps, dtype=np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS)
    return cv2.warpAffine(bgr, matrix, (112, 112), borderValue=0.0)


def embed(image, box):
    """一张脸 → 512 维归一化向量。模型不在时退回 16×16 缩略图。"""
    if not models_available():
        return _embed_placeholder(image)

    _load()
    aligned = _align(image, box)
    blob = (aligned.astype(np.float32) - 127.5) / 127.5
    blob = blob.transpose(2, 0, 1)[None]
    vector = _enc_session.run(None, {_enc_session.get_inputs()[0].name: blob})[0][0]
    norm = float(np.linalg.norm(vector)) or 1.0
    return (vector / norm).tolist()


def _embed_placeholder(image):
    image = _center_square(image.convert("RGB")).resize((16, 16))
    vector = []
    for r, g, b in image.getdata():
        vector.extend((r / 255.0 - 0.5, g / 255.0 - 0.5, b / 255.0 - 0.5))
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def match(vector, faces, top_k=3, threshold=0.0):
    """1:N 比对：每人取最像的一张参考脸作为他的分数。"""
    best = {}
    for face in faces:
        person_id = face.get("person_id")
        embedding = face.get("embedding") or []
        if not person_id or not embedding:
            continue
        score = cosine(vector, embedding)
        if person_id not in best or score > best[person_id]:
            best[person_id] = score
    ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)
    return [
        {"person_id": person_id, "score": round(score, 4)}
        for person_id, score in ranked[:top_k]
        if score >= threshold
    ]


def _center_square(image):
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))
