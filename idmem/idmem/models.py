# -*- coding: utf-8 -*-
"""内核的五个名词。

context 不是存下来的东西，是每轮对话现算的注入包，所以这里没有它。
"""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Person:
    id: str
    name: str
    relation: str = ""
    status: str = "provisional"   # provisional | confirmed | deleted
    created_at: str = ""
    deleted_at: str | None = None


@dataclass
class Media:
    id: str
    sha256: str = ""
    thumb_path: str = ""
    width: int = 0
    height: int = 0
    source: str = "chat"
    created_at: str = ""


@dataclass
class Observation:
    """一次「我猜这是谁」。可确认、可撤销，本身不是事实。"""
    id: str
    media_id: str
    face_index: int = 0
    bbox: dict = field(default_factory=dict)
    person_id: str | None = None
    score: float = 0.0
    threshold: float = 0.0
    encoder_version: str = ""
    status: str = "pending"       # pending | confirmed | rejected
    created_at: str = ""
    decided_at: str | None = None


@dataclass
class Assertion:
    """一条已成立的关系或事实。「这张图里有妈妈」「妈妈爱做醉鸡」。"""
    id: str
    person_id: str
    kind: str                     # appears_in | fact | relation
    media_id: str | None = None
    text: str | None = None
    observation_id: str | None = None
    created_at: str = ""
    revoked_at: str | None = None


@dataclass
class Message:
    id: int
    session_id: str
    role: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
