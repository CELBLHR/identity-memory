# -*- coding: utf-8 -*-
"""SQLite 存储：人物注册表 + 聊天记录。"""
import json
import os
import sqlite3
import time
import uuid

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "demo.db")


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init():
    with _conn() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS people("
            " id TEXT PRIMARY KEY, name TEXT, relation TEXT,"
            " embeddings TEXT, created_at TEXT)")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS messages("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT, text TEXT,"
            " meta TEXT, created_at TEXT)")


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def list_people():
    init()
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM people ORDER BY created_at").fetchall()
    result = []
    for row in rows:
        item = dict(row)
        try:
            item["embeddings"] = json.loads(item.get("embeddings") or "[]")
        except Exception:
            item["embeddings"] = []
        result.append(item)
    return result


def add_person(name, relation, embeddings):
    init()
    person_id = "p_" + uuid.uuid4().hex[:8]
    with _conn() as conn:
        conn.execute(
            "INSERT INTO people(id, name, relation, embeddings, created_at)"
            " VALUES(?,?,?,?,?)",
            (person_id, name, relation,
             json.dumps(embeddings, ensure_ascii=False), _now()))
    return person_id


def delete_person(person_id):
    init()
    with _conn() as conn:
        conn.execute("DELETE FROM people WHERE id=?", (person_id,))


def add_message(role, text, meta=None):
    init()
    with _conn() as conn:
        conn.execute(
            "INSERT INTO messages(role, text, meta, created_at) VALUES(?,?,?,?)",
            (role, text, json.dumps(meta or {}, ensure_ascii=False), _now()))


def list_messages(limit=50):
    init()
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    result = []
    for row in reversed(rows):
        item = dict(row)
        try:
            item["meta"] = json.loads(item.get("meta") or "{}")
        except Exception:
            item["meta"] = {}
        result.append(item)
    return result


def reset_messages():
    init()
    with _conn() as conn:
        conn.execute("DELETE FROM messages")
