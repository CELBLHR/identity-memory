# -*- coding: utf-8 -*-
"""人物身份识别的最小实现（研究用占位编码器）。

这里刻意把"检测/编码"和"对话"分开，模拟真实方案里的边界：
- 编码器负责把图变成身份向量（生产环境应换成 ArcFace/InsightFace）；
- 对话层只拿 person_id/name/confidence，不接触 embedding 或原图。

当前占位编码器：灰度缩略图 + L2 归一化。它只能区分"外观差异较大"的图，
不具备真实人脸识别能力，目的是先把 注册→识别→阈值→注入上下文 的链路跑通。
"""
import io
import math

from PIL import Image

DIM = 16
UNKNOWN_THRESHOLD = 0.97   # 占位编码器区分度低，阈值偏高；换真模型后重调


def embed(data: bytes):
    """把图片编码成归一化向量（占位实现）。"""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image = _center_square(image).resize((DIM, DIM))
    # 用 RGB 而不是灰度：灰度会把颜色差异抹掉，陌生人也会被认成同一个人
    vector = []
    for r, g, b in image.getdata():
        vector.extend((r / 255.0 - 0.5, g / 255.0 - 0.5, b / 255.0 - 0.5))
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def detect_faces(data: bytes):
    """返回人脸框列表（占位：整张图当作一张人脸）。"""
    image = Image.open(io.BytesIO(data))
    width, height = image.size
    return [{"x": 0, "y": 0, "w": width, "h": height}]


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def identify(data: bytes, people, threshold=UNKNOWN_THRESHOLD):
    """在人物库里做 1:N 检索，返回排序后的候选与是否越阈值。"""
    vector = embed(data)
    matches = []
    for person in people:
        best = 0.0
        for stored in person.get("embeddings") or []:
            best = max(best, cosine(vector, stored))
        matches.append({
            "person_id": person["id"],
            "name": person["name"],
            "relation": person.get("relation") or "",
            "score": round(best, 4),
        })
    matches.sort(key=lambda item: item["score"], reverse=True)
    top = matches[0] if matches else None
    return {
        "faces": len(detect_faces(data)),
        "matches": matches[:3],
        "identified": bool(top and top["score"] >= threshold),
        "top": top,
        "threshold": threshold,
    }


def _center_square(image):
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))
