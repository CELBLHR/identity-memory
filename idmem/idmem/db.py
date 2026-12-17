# -*- coding: utf-8 -*-
"""SQLite 存储层。

v0.2a：会话（session）与消息（message）落库。
person / media / observation / assertion 四张表先建好，留给身份链路。

每次操作开一个连接（SQLite 很便宜），避免线程绑定问题。
"""
import contextlib
import json
import os
import sqlite3
import time
import uuid

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.path.join(BASE, "data", "idmem.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS session (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL DEFAULT '新对话',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS person (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    relation    TEXT,
    status      TEXT NOT NULL DEFAULT 'provisional',
    created_at  TEXT NOT NULL,
    deleted_at  TEXT
);

CREATE TABLE IF NOT EXISTS media (
    id          TEXT PRIMARY KEY,
    sha256      TEXT,
    thumb_path  TEXT,
    width       INTEGER,
    height      INTEGER,
    source      TEXT NOT NULL DEFAULT 'chat',
    caption     TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observation (
    id              TEXT PRIMARY KEY,
    media_id        TEXT NOT NULL,
    face_index      INTEGER NOT NULL DEFAULT 0,
    bbox            TEXT,
    person_id       TEXT,
    score           REAL,
    threshold       REAL,
    encoder_version TEXT,
    embedding       TEXT,
    status          TEXT NOT NULL DEFAULT 'pending',
    created_at      TEXT NOT NULL,
    decided_at      TEXT
);

CREATE TABLE IF NOT EXISTS pending_question (
    id             TEXT PRIMARY KEY,
    session_id     TEXT NOT NULL,
    observation_id TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'open',
    created_at     TEXT NOT NULL,
    closed_at      TEXT
);

CREATE TABLE IF NOT EXISTS face (
    id              TEXT PRIMARY KEY,
    person_id       TEXT NOT NULL,
    media_id        TEXT NOT NULL,
    observation_id  TEXT,
    embedding       TEXT NOT NULL,
    encoder_version TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assertion (
    id             TEXT PRIMARY KEY,
    person_id      TEXT NOT NULL,
    kind           TEXT NOT NULL,
    media_id       TEXT,
    text           TEXT,
    observation_id TEXT,
    created_at     TEXT NOT NULL,
    revoked_at     TEXT
);

CREATE TABLE IF NOT EXISTS message (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role       TEXT NOT NULL,
    text       TEXT NOT NULL,
    meta       TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_message_session ON message(session_id, id);
CREATE INDEX IF NOT EXISTS idx_observation_media ON observation(media_id);
CREATE INDEX IF NOT EXISTS idx_assertion_person ON assertion(person_id);
CREATE INDEX IF NOT EXISTS idx_face_person ON face(person_id);
CREATE INDEX IF NOT EXISTS idx_question_session ON pending_question(session_id, status);
CREATE INDEX IF NOT EXISTS idx_session_updated ON session(updated_at);
"""


def db_path():
    return os.environ.get("IDMEM_DB") or DEFAULT_DB


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def init(conn):
    conn.executescript(SCHEMA)
    _migrate(conn)
    _backfill_sessions(conn)


def _migrate(conn):
    """老库补列（SQLite 的 ADD COLUMN 很便宜）。"""
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(media)")]
    if "caption" not in columns:
        conn.execute("ALTER TABLE media ADD COLUMN caption TEXT")

    columns = [row["name"] for row in conn.execute("PRAGMA table_info(observation)")]
    if "embedding" not in columns:
        conn.execute("ALTER TABLE observation ADD COLUMN embedding TEXT")


def _backfill_sessions(conn):
    """把 v0.1 遗留的、没有 session 记录的消息归到一个会话里。"""
    rows = conn.execute(
        "SELECT DISTINCT session_id FROM message"
        " WHERE session_id NOT IN (SELECT id FROM session)"
    ).fetchall()
    for row in rows:
        sid = row["session_id"]
        first = conn.execute(
            "SELECT text, created_at FROM message"
            " WHERE session_id=? AND role='user' ORDER BY id LIMIT 1",
            (sid,),
        ).fetchone()
        title = (first["text"][:20] if first else "旧会话") or "旧会话"
        created = first["created_at"] if first else now()
        conn.execute(
            "INSERT INTO session(id, title, created_at, updated_at) VALUES(?,?,?,?)",
            (sid, title, created, created),
        )


_INITIALIZED = set()


@contextlib.contextmanager
def open_db(path=None):
    target = path or db_path()
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        if target not in _INITIALIZED:
            init(conn)
            _INITIALIZED.add(target)
        yield conn
        conn.commit()
    finally:
        conn.close()


# --- session -------------------------------------------------------------

def create_session(conn, title="新对话"):
    session_id = "s_" + uuid.uuid4().hex[:8]
    stamp = now()
    conn.execute(
        "INSERT INTO session(id, title, created_at, updated_at) VALUES(?,?,?,?)",
        (session_id, title, stamp, stamp),
    )
    return session_id


def session_exists(conn, session_id):
    return conn.execute(
        "SELECT 1 FROM session WHERE id=?", (session_id,)
    ).fetchone() is not None


def ensure_session(conn, session_id):
    if session_exists(conn, session_id):
        return False
    stamp = now()
    conn.execute(
        "INSERT INTO session(id, title, created_at, updated_at) VALUES(?,?,?,?)",
        (session_id, "新对话", stamp, stamp),
    )
    return True


def touch_session(conn, session_id):
    conn.execute(
        "UPDATE session SET updated_at=? WHERE id=?", (now(), session_id)
    )


def set_title_from_text(conn, session_id, text):
    """标题还是默认值时，用第一条用户消息起个名。"""
    row = conn.execute(
        "SELECT title FROM session WHERE id=?", (session_id,)
    ).fetchone()
    if not row or row["title"] != "新对话":
        return
    title = " ".join((text or "").split())[:20] or "新对话"
    conn.execute("UPDATE session SET title=? WHERE id=?", (title, session_id))


def list_sessions(conn, limit=100):
    rows = conn.execute(
        "SELECT s.id, s.title, s.created_at, s.updated_at,"
        " (SELECT COUNT(*) FROM message m WHERE m.session_id=s.id) AS message_count,"
        " (SELECT text FROM message m WHERE m.session_id=s.id"
        "   ORDER BY id DESC LIMIT 1) AS last_text"
        " FROM session s ORDER BY s.updated_at DESC, s.created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(row) for row in rows]


def delete_session(conn, session_id):
    conn.execute("DELETE FROM message WHERE session_id=?", (session_id,))
    conn.execute("DELETE FROM session WHERE id=?", (session_id,))


# --- media / observation -------------------------------------------------

def data_dir():
    return os.path.dirname(db_path())


def media_dir():
    path = os.path.join(data_dir(), "media")
    os.makedirs(path, exist_ok=True)
    return path


def add_media(conn, sha256, width, height, source="chat"):
    row = conn.execute("SELECT id FROM media WHERE sha256=?", (sha256,)).fetchone()
    if row:
        return row["id"], False
    media_id = "m_" + uuid.uuid4().hex[:8]
    conn.execute(
        "INSERT INTO media(id, sha256, thumb_path, width, height, source, created_at)"
        " VALUES(?,?,?,?,?,?,?)",
        (media_id, sha256, "", width, height, source, now()),
    )
    return media_id, True


def set_thumb_path(conn, media_id, path):
    conn.execute("UPDATE media SET thumb_path=? WHERE id=?", (path, media_id))


def set_caption(conn, media_id, caption):
    conn.execute("UPDATE media SET caption=? WHERE id=?", (caption, media_id))


def get_media(conn, media_id):
    row = conn.execute("SELECT * FROM media WHERE id=?", (media_id,)).fetchone()
    return dict(row) if row else None


def add_observation(conn, media_id, face_index, bbox, person_id=None,
                    score=None, threshold=None, encoder_version="", embedding=None,
                    status="pending"):
    observation_id = "o_" + uuid.uuid4().hex[:8]
    conn.execute(
        "INSERT INTO observation(id, media_id, face_index, bbox, person_id, score,"
        " threshold, encoder_version, embedding, status, created_at)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (observation_id, media_id, face_index, json.dumps(bbox or []), person_id,
         score, threshold, encoder_version,
         json.dumps(embedding) if embedding else None, status, now()),
    )
    return observation_id


def list_observations(conn, media_id):
    rows = conn.execute(
        "SELECT * FROM observation WHERE media_id=? ORDER BY face_index",
        (media_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def get_observation(conn, observation_id):
    row = conn.execute(
        "SELECT * FROM observation WHERE id=?", (observation_id,)
    ).fetchone()
    return dict(row) if row else None


def decide_observation(conn, observation_id, status, person_id=None):
    conn.execute(
        "UPDATE observation SET status=?, person_id=?, decided_at=? WHERE id=?",
        (status, person_id, now(), observation_id),
    )


def set_candidate(conn, observation_id, person_id, score):
    """给 pending 观测写上「可能是谁」；确认前它只是候选，不是绑定。"""
    conn.execute(
        "UPDATE observation SET person_id=?, score=? WHERE id=?",
        (person_id, score, observation_id),
    )


def delete_media(conn, media_id):
    """删图：观测、断言、消息引用、磁盘缩略图一起清。"""
    media = get_media(conn, media_id)
    if not media:
        return False
    conn.execute("DELETE FROM observation WHERE media_id=?", (media_id,))
    conn.execute(
        "UPDATE assertion SET revoked_at=? WHERE media_id=? AND revoked_at IS NULL",
        (now(), media_id),
    )
    conn.execute("DELETE FROM media WHERE id=?", (media_id,))

    path = media.get("thumb_path") or ""
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass

    for row in conn.execute("SELECT id, meta FROM message").fetchall():
        try:
            meta = json.loads(row["meta"] or "{}")
        except Exception:
            continue
        if meta.get("media_id") == media_id:
            meta.pop("media_id", None)
            conn.execute(
                "UPDATE message SET meta=? WHERE id=?",
                (json.dumps(meta, ensure_ascii=False), row["id"]),
            )
    return True


def media_ids_in_session(conn, session_id):
    ids = []
    rows = conn.execute(
        "SELECT meta FROM message WHERE session_id=?", (session_id,)
    ).fetchall()
    for row in rows:
        try:
            meta = json.loads(row["meta"] or "{}")
        except Exception:
            continue
        media_id = meta.get("media_id")
        if media_id and media_id not in ids:
            ids.append(media_id)
    return ids


def is_media_referenced(conn, media_id, exclude_session=None):
    query = "SELECT session_id, meta FROM message"
    params = ()
    if exclude_session:
        query += " WHERE session_id != ?"
        params = (exclude_session,)
    for row in conn.execute(query, params):
        try:
            meta = json.loads(row["meta"] or "{}")
        except Exception:
            continue
        if meta.get("media_id") == media_id:
            return True
    return False


def purge_session(conn, session_id):
    """删会话，并清掉只属于它的图片。返回被删掉的 media id。"""
    orphans = [
        media_id for media_id in media_ids_in_session(conn, session_id)
        if not is_media_referenced(conn, media_id, exclude_session=session_id)
    ]
    conn.execute("DELETE FROM message WHERE session_id=?", (session_id,))
    conn.execute("DELETE FROM session WHERE id=?", (session_id,))
    for media_id in orphans:
        delete_media(conn, media_id)
    return orphans


# --- person / assertion --------------------------------------------------

def create_person(conn, name, relation="", status="confirmed"):
    person_id = "p_" + uuid.uuid4().hex[:8]
    conn.execute(
        "INSERT INTO person(id, name, relation, status, created_at)"
        " VALUES(?,?,?,?,?)",
        (person_id, name, relation, status, now()),
    )
    return person_id


def get_person(conn, person_id):
    row = conn.execute("SELECT * FROM person WHERE id=?", (person_id,)).fetchone()
    return dict(row) if row else None


def list_people(conn):
    rows = conn.execute(
        "SELECT p.*,"
        " (SELECT COUNT(*) FROM assertion a"
        "   WHERE a.person_id=p.id AND a.revoked_at IS NULL) AS assertion_count"
        " FROM person p WHERE p.status != 'deleted'"
        " ORDER BY p.created_at"
    ).fetchall()
    return [dict(row) for row in rows]


def delete_person(conn, person_id):
    """软删人：撤销断言，并把借它确认过的观测退回 pending。"""
    stamp = now()
    conn.execute(
        "UPDATE person SET status='deleted', deleted_at=? WHERE id=?",
        (stamp, person_id),
    )
    conn.execute(
        "UPDATE assertion SET revoked_at=? WHERE person_id=? AND revoked_at IS NULL",
        (stamp, person_id),
    )
    conn.execute(
        "UPDATE observation SET status='pending', person_id=NULL, decided_at=NULL"
        " WHERE person_id=?",
        (person_id,),
    )


def add_assertion(conn, person_id, kind, media_id=None, observation_id=None, text=None):
    assertion_id = "a_" + uuid.uuid4().hex[:8]
    conn.execute(
        "INSERT INTO assertion(id, person_id, kind, media_id, text, observation_id, created_at)"
        " VALUES(?,?,?,?,?,?,?)",
        (assertion_id, person_id, kind, media_id, text, observation_id, now()),
    )
    return assertion_id


def list_assertions(conn, person_id):
    rows = conn.execute(
        "SELECT * FROM assertion WHERE person_id=? AND revoked_at IS NULL"
        " ORDER BY created_at DESC",
        (person_id,),
    ).fetchall()
    return [dict(row) for row in rows]


# --- face ----------------------------------------------------------------

def add_face(conn, person_id, media_id, observation_id, embedding, encoder_version=""):
    face_id = "f_" + uuid.uuid4().hex[:8]
    conn.execute(
        "INSERT INTO face(id, person_id, media_id, observation_id, embedding,"
        " encoder_version, created_at) VALUES(?,?,?,?,?,?,?)",
        (face_id, person_id, media_id, observation_id,
         json.dumps(embedding), encoder_version, now()),
    )
    return face_id


def list_faces(conn, person_id):
    rows = conn.execute(
        "SELECT * FROM face WHERE person_id=? ORDER BY created_at", (person_id,)
    ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        try:
            item["embedding"] = json.loads(item["embedding"])
        except Exception:
            item["embedding"] = []
        out.append(item)
    return out


def all_faces(conn):
    out = []
    for row in conn.execute("SELECT * FROM face"):
        item = dict(row)
        try:
            item["embedding"] = json.loads(item["embedding"])
        except Exception:
            item["embedding"] = []
        if item["embedding"]:
            out.append(item)
    return out


def set_observation_embedding(conn, observation_id, embedding):
    conn.execute(
        "UPDATE observation SET embedding=? WHERE id=?",
        (json.dumps(embedding), observation_id),
    )


# --- pending question ----------------------------------------------------

def open_question(conn, session_id, observation_id):
    conn.execute(
        "UPDATE pending_question SET status='expired', closed_at=?"
        " WHERE session_id=? AND status='open'", (now(), session_id))
    question_id = "q_" + uuid.uuid4().hex[:8]
    conn.execute(
        "INSERT INTO pending_question(id, session_id, observation_id, status, created_at)"
        " VALUES(?,?,?,?,?)",
        (question_id, session_id, observation_id, "open", now()),
    )
    return question_id


def get_open_question(conn, session_id):
    row = conn.execute(
        "SELECT * FROM pending_question WHERE session_id=? AND status='open'"
        " ORDER BY created_at DESC LIMIT 1", (session_id,)).fetchone()
    return dict(row) if row else None


def close_question(conn, question_id, status="answered"):
    conn.execute(
        "UPDATE pending_question SET status=?, closed_at=? WHERE id=?",
        (status, now(), question_id),
    )


# --- message -------------------------------------------------------------

def add_message(conn, session_id, role, text, meta=None):
    cur = conn.execute(
        "INSERT INTO message(session_id, role, text, meta, created_at)"
        " VALUES(?,?,?,?,?)",
        (session_id, role, text, json.dumps(meta or {}, ensure_ascii=False), now()),
    )
    touch_session(conn, session_id)
    return cur.lastrowid


def list_messages(conn, session_id, limit=200):
    rows = conn.execute(
        "SELECT * FROM message WHERE session_id=? ORDER BY id DESC LIMIT ?",
        (session_id, limit),
    ).fetchall()
    items = []
    for row in reversed(rows):
        item = dict(row)
        try:
            item["meta"] = json.loads(item.get("meta") or "{}")
        except Exception:
            item["meta"] = {}
        items.append(item)
    return items
