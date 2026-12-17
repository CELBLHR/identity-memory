# -*- coding: utf-8 -*-
"""HTTP 服务。

v0.3a：图片上传 → media 落库 → pending 观测；对话仍是流式。
"""
from functools import lru_cache
import hashlib
import io
import json
import logging
import os

from PIL import Image, ImageOps
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import __version__, db, identity
from .context import build_context, label, media_view, position_of, render
from .llm import LLMError, get_llm, image_part

PKG = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(PKG, "web")

logger = logging.getLogger("idmem")

MAX_UPLOAD = 10 * 1024 * 1024
THUMB_MAX = 512
MAX_FACES = 12          # 处理上限：超过的人脸只记位置，不编码

BASE_PROMPT = (
    "你是一个通用对话助手。\n"
    "用户发来的图片你能直接看到：画面里有什么就说什么，看不清可以说照片糊。\n"
    "不要主动猜测或指认照片里的人是谁。你只认得【你记得的事】里提到的人；"
    "没提到的，就说不认识，不要报名字。\n"
    "【你记得的事】是你本来的记忆：像回忆一样自然说出来，不要说“系统”“记录”“已确认”这类词，"
    "也不要逐条念。里面明确说了是谁，就以它为准；照片糊可以顺口提一句。\n"
    "这些只是参考，不要求你全部说出来；用户没问、或跟话题无关时，就不用提。\n"
    "别总说“不敢认”“怕认错”这类自我免责的话：说“你认得”的就直接讲，"
    "说“应该是”的就讲得肯定些、留半句余地，说“拿不准”的才反问。\n"
    "不确定的事直接说不确定，不要编造。\n"
    "回答简短、口语化，两三句就够。"
)

PERSONA_FILE = os.path.join(os.path.dirname(PKG), "persona.txt")


@lru_cache(maxsize=1)
def persona_text():
    """人设是可选的第二层：环境变量优先，其次 persona.txt，都没有就纯通用。"""
    override = (os.environ.get("IDMEM_PERSONA") or "").strip()
    if override:
        return override
    if os.path.exists(PERSONA_FILE):
        with open(PERSONA_FILE, encoding="utf-8") as fh:
            return fh.read().strip()
    return ""


def system_messages():
    messages = [{"role": "system", "content": BASE_PROMPT}]
    persona = persona_text()
    if persona:
        messages.append({"role": "system", "content": persona})
    return messages


def ok(data):
    return JSONResponse({"ok": True, "data": data})


def err(message, status=400):
    return JSONResponse({"ok": False, "error": message}, status_code=status)


def sse(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def trace_turn(session_id, messages):
    """IDMEM_TRACE=1 时，把实际发给模型的 messages 落盘（图片只记录大小）。"""
    if os.environ.get("IDMEM_TRACE") != "1":
        return
    safe = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    parts.append({"type": "image_url", "bytes": len(url)})
                else:
                    parts.append(part)
            content = parts
        safe.append({"role": message.get("role"), "content": content})
    path = os.path.join(db.data_dir(), "trace.jsonl")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"session_id": session_id, "messages": safe},
                            ensure_ascii=False) + "\n")


EXTRACT_PROMPT = (
    "你只做信息抽取，不聊天。用户刚被问“照片里这个人是谁”，下面是他的回答。\n"
    "只输出一行 JSON，不要解释、不要代码块：\n"
    '{"intent":"identify|reject|unrelated","name":"人名或称呼，没有就空","where":"left|right|center|none"}\n'
    "identify = 给出了这个人是谁，或者说“对/是/就是他”；\n"
    "reject = 明确说不认识、不是他；unrelated = 没有在回答这个问题。\n"
    "where 记录他说的是哪一位：左边那个 left、右边那个 right、中间那个 center，没提就 none。\n"
    "如果回答只是肯定（对、是、嗯、就是他），且上面给了候选，就返回候选的名字。"
)


def extract_answer(llm, text, candidate=""):
    """把用户的回答翻成 {intent, name}；带候选时，肯定句直接落到候选上。"""
    hint = "候选：%s" % candidate if candidate else "候选：无"
    reply = llm.chat([
        {"role": "system", "content": EXTRACT_PROMPT + "\n" + hint},
        {"role": "user", "content": "回答：" + text},
    ])
    start = reply.find("{")
    end = reply.rfind("}")
    if start < 0 or end <= start:
        return {"intent": "unrelated", "name": "", "where": "none"}
    try:
        data = json.loads(reply[start:end + 1])
    except Exception:
        return {"intent": "unrelated", "name": "", "where": "none"}
    intent = str(data.get("intent") or "unrelated").strip()
    if intent not in ("identify", "reject", "unrelated"):
        intent = "unrelated"
    where = str(data.get("where") or "none").strip()
    if where not in ("left", "right", "center", "none"):
        where = "none"
    return {"intent": intent, "name": str(data.get("name") or "").strip(), "where": where}


def observation_position(conn, observation):
    try:
        box = json.loads(observation.get("bbox") or "{}")
    except Exception:
        box = {}
    source = db.get_media(conn, observation["media_id"]) or {}
    return position_of(box, source.get("width") or 0, source.get("height") or 0)


def apply_answer(conn, observation, intent, name):
    position = observation_position(conn, observation)
    if intent == "identify" and name:
        row = conn.execute(
            "SELECT id FROM person WHERE name=? AND status != 'deleted'", (name,)
        ).fetchone()
        person_id = row["id"] if row else db.create_person(conn, name, "", "confirmed")
        db.decide_observation(conn, observation["id"], "confirmed", person_id)
        db.add_assertion(conn, person_id, "appears_in",
                         media_id=observation["media_id"], observation_id=observation["id"])
        if observation.get("embedding"):
            db.add_face(conn, person_id, observation["media_id"], observation["id"],
                        json.loads(observation["embedding"]), identity.ENCODER_VERSION)
        return {"intent": intent, "name": name, "person_id": person_id,
                "position": position, "media_id": observation["media_id"]}
    if intent == "reject":
        db.decide_observation(conn, observation["id"], "rejected", None)
        return {"intent": intent, "name": "", "person_id": None,
                "position": position, "media_id": observation["media_id"]}
    return {"intent": "unrelated", "name": "", "person_id": None,
            "position": position, "media_id": observation["media_id"]}


def resolve_answer(session_id, text, llm):
    """用户这轮在回答“这是谁”吗？是就绑定/拒绝，然后关掉问题。"""
    if not session_id or not text.strip():
        return None
    with db.open_db() as conn:
        question = db.get_open_question(conn, session_id)
        if not question:
            return None
        observation = db.get_observation(conn, question["observation_id"])
        if not observation or observation.get("status") != "pending":
            db.close_question(conn, question["id"], "expired")
            return None

    try:
        candidate_name = ""
        if observation.get("person_id"):
            with db.open_db() as conn:
                row = db.get_person(conn, observation["person_id"])
                candidate_name = row["name"] if row else ""
        parsed = extract_answer(llm, text, candidate_name)
    except Exception as exc:
        logger.warning("回答抽取失败：%s", exc)
        with db.open_db() as conn:
            db.close_question(conn, question["id"], "expired")
        return None

    with db.open_db() as conn:
        if parsed.get("where") and parsed["where"] != "none":
            pending = [item for item in db.list_observations(conn, observation["media_id"])
                       if item.get("status") == "pending"]
            if len(pending) > 1:
                def left_x(item):
                    try:
                        return json.loads(item.get("bbox") or "{}").get("x", 0)
                    except Exception:
                        return 0
                pending.sort(key=left_x)
                if parsed["where"] == "left":
                    observation = pending[0]
                elif parsed["where"] == "right":
                    observation = pending[-1]
                else:
                    observation = pending[len(pending) // 2]

        result = apply_answer(conn, observation, parsed["intent"], parsed["name"])
        db.close_question(conn, question["id"],
                          "expired" if parsed["intent"] == "unrelated" else "answered")

    # 答完之后，如果这张图还有别的脸没确认，接着问下一个
    if result["intent"] in ("identify", "reject"):
        maybe_open_question(session_id, result["media_id"])
    return result


def try_bind_from_message(session_id, media_id, text, llm):
    """发图时顺口介绍（“这是我室友阿哲”）也能直接绑定。"""
    if not media_id or not text.strip():
        return None
    with db.open_db() as conn:
        pending = [item for item in db.list_observations(conn, media_id)
                   if item.get("status") == "pending"]
        if not pending:
            return None
        candidate = ""
        for item in pending:
            if item.get("person_id"):
                person = db.get_person(conn, item["person_id"])
                candidate = person["name"] if person else ""
                break

    try:
        parsed = extract_answer(llm, text, candidate)
    except Exception as exc:
        logger.warning("介绍解析失败：%s", exc)
        return None
    if parsed["intent"] != "identify" or not parsed["name"]:
        return None

    with db.open_db() as conn:
        def left_x(item):
            try:
                return json.loads(item.get("bbox") or "{}").get("x", 0)
            except Exception:
                return 0

        def area(item):
            try:
                box = json.loads(item.get("bbox") or "{}")
                return box.get("w", 0) * box.get("h", 0)
            except Exception:
                return 0

        if parsed["where"] != "none" and len(pending) > 1:
            pending.sort(key=left_x)
            if parsed["where"] == "left":
                target = pending[0]
            elif parsed["where"] == "right":
                target = pending[-1]
            else:
                target = pending[len(pending) // 2]
        else:
            target = max(pending, key=area)
        return apply_answer(conn, target, "identify", parsed["name"])


def maybe_open_question(session_id, media_id):
    """发完图后，如果还有没确认的脸，开一个问题等下一轮回答。"""
    if not session_id or not media_id:
        return
    with db.open_db() as conn:
        pending = [item for item in db.list_observations(conn, media_id)
                   if item.get("status") == "pending"]
        if not pending:
            return

        def area(item):
            try:
                box = json.loads(item.get("bbox") or "{}")
                return box.get("w", 0) * box.get("h", 0)
            except Exception:
                return 0

        largest = max(pending, key=area)
        db.open_question(conn, session_id, largest["id"])


def prepare_turn(text, session_id, media_id=None, no_context=False, just_confirmed=None):
    """落用户消息、确定会话、取历史，返回 (session_id, messages)。

    本轮带图时，最后一条用户消息用多模态格式（文字 + 图片）；
    历史里的图片改用图说文本，避免每轮重复传图。
    """
    context = build_context(session_id, text, media_id)
    head = system_messages()
    extra = None if (no_context or os.environ.get("IDMEM_NO_CONTEXT") == "1") else render(context)
    if extra:
        head.append({"role": "system", "content": extra})
    if just_confirmed and just_confirmed.get("intent") == "identify":
        where = just_confirmed.get("position") or "照片里"
        head.append({"role": "system", "content":
                     "- 你刚确认了：%s那位是%s。下一句自然应一声就行，别再问是谁。"
                     % (where, just_confirmed["name"])})

    meta = {"media_id": media_id} if media_id else {}
    with db.open_db() as conn:
        if not session_id:
            session_id = db.create_session(conn)
        else:
            db.ensure_session(conn, session_id)
        db.add_message(conn, session_id, "user", text, meta)
        db.set_title_from_text(conn, session_id, text or "照片")
        history = db.list_messages(conn, session_id, limit=20)

        labels = {}
        for item in history:
            media = (item.get("meta") or {}).get("media_id")
            if media and media not in labels:
                labels[media] = label(media_view(conn, media))

        current_path = ""
        if media_id:
            row = db.get_media(conn, media_id)
            current_path = (row or {}).get("thumb_path") or ""

    messages = list(head)
    last_index = len(history) - 1
    for index, item in enumerate(history):
        media = (item.get("meta") or {}).get("media_id")
        if media and index == last_index and current_path and os.path.exists(current_path):
            parts = []
            if item["text"]:
                parts.append({"type": "text", "text": item["text"]})
            with open(current_path, "rb") as fh:
                parts.append(image_part(fh.read()))
            messages.append({"role": item["role"], "content": parts})
            continue

        content = item["text"]
        if media:
            rendered = labels.get(media) or ""
            if rendered and rendered != "[图片]":
                content = (content + "\n[图片]：" + rendered).strip()
            else:
                content = (content + "\n[图片]").strip()
        messages.append({"role": item["role"], "content": content})

    trace_turn(session_id, messages)
    return session_id, messages


async def index(request):
    return FileResponse(os.path.join(WEB, "index.html"))


async def health(request):
    llm = request.app.state.llm
    return ok({
        "service": "idmem",
        "version": __version__,
        "llm": llm.name,
        "model": llm.model,
    })


async def sessions(request):
    if request.method == "POST":
        with db.open_db() as conn:
            session_id = db.create_session(conn)
        return ok({"id": session_id, "title": "新对话"})
    with db.open_db() as conn:
        return ok(db.list_sessions(conn))


async def session_item(request):
    session_id = request.path_params["session_id"]
    with db.open_db() as conn:
        if not db.session_exists(conn, session_id):
            return err("会话不存在", 404)
        removed = db.purge_session(conn, session_id)
    return ok({"deleted": session_id, "media_removed": removed})


def flatten(image):
    """统一成 RGB：带透明通道的图合成到白底，避免 PNG 变黑。"""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return image.convert("RGB")


def backfill_candidates(conn, observations):
    """老图重传时（去重命中），给还没有候选的观测补一次比对。"""
    faces = db.all_faces(conn)
    if not faces:
        return
    for observation in observations:
        if observation.get("person_id") or not observation.get("embedding"):
            continue
        try:
            vector = json.loads(observation["embedding"])
        except Exception:
            continue
        candidates = identity.match(vector, faces, top_k=1,
                                    threshold=identity.MATCH_THRESHOLD)
        if candidates:
            db.set_candidate(conn, observation["id"],
                             candidates[0]["person_id"], candidates[0]["score"])


def store_media(conn, image, digest, width, height):
    """落 media + 缩略图 + 每张脸的观测与向量；返回 (media_id, 是否新建)。"""
    media_id, created = db.add_media(conn, digest, width, height)
    if not created:
        backfill_candidates(conn, db.list_observations(conn, media_id))
        return media_id, False

    thumb = image.copy()
    thumb.thumbnail((THUMB_MAX, THUMB_MAX))
    path = os.path.join(db.media_dir(), media_id + ".jpg")
    thumb.save(path, "JPEG", quality=85)
    db.set_thumb_path(conn, media_id, path)

    for index, face in enumerate(identity.detect_faces(image)):
        if index >= MAX_FACES:
            db.add_observation(
                conn, media_id, index, face,
                score=face.get("score"),
                encoder_version=identity.ENCODER_VERSION,
                status="ignored",
            )
            continue

        vector = None
        try:
            vector = identity.embed(image, face)
        except Exception as exc:
            logger.warning("编码失败 media=%s：%s", media_id, exc)
        observation_id = db.add_observation(
            conn, media_id, index, face,
            score=face.get("score"),
            encoder_version=identity.ENCODER_VERSION,
            embedding=vector,
        )
        if vector:
            candidates = identity.match(vector, db.all_faces(conn), top_k=1,
                                        threshold=identity.MATCH_THRESHOLD)
            if candidates:
                db.set_candidate(conn, observation_id,
                                 candidates[0]["person_id"], candidates[0]["score"])
    return media_id, True


async def upload_media(request):
    try:
        form = await request.form()
    except Exception:
        return err("需要 multipart/form-data")
    upload = form.get("file")
    if upload is None or not getattr(upload, "filename", ""):
        return err("缺少 file 字段")
    raw = await upload.read()
    if not raw:
        return err("空文件")
    if len(raw) > MAX_UPLOAD:
        return err("图片太大（上限 10MB）", 413)

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
        image = flatten(ImageOps.exif_transpose(image))
    except Exception as exc:
        logger.warning("图片解析失败：%s", exc)
        return err("图片无法解析，换一张试试")

    width, height = image.size
    digest = hashlib.sha256(raw).hexdigest()

    with db.open_db() as conn:
        media_id, created = store_media(conn, image, digest, width, height)
        media = db.get_media(conn, media_id) or {}
        observations = db.list_observations(conn, media_id)

    caption = media.get("caption") or ""
    thumb_path = media.get("thumb_path") or ""
    if not caption and thumb_path and os.path.exists(thumb_path):
        try:
            with open(thumb_path, "rb") as fh:
                caption = await run_in_threadpool(request.app.state.llm.describe, fh.read())
        except LLMError as exc:
            logger.warning("图说失败 media=%s：%s", media_id, exc)
            caption = ""
        except Exception as exc:
            logger.warning("图说异常 media=%s：%s", media_id, exc)
            caption = ""
        if caption:
            with db.open_db() as conn:
                db.set_caption(conn, media_id, caption)

    return ok({
        "media_id": media_id,
        "width": width,
        "height": height,
        "face_count": len(observations),
        "deduped": not created,
        "caption": caption,
    })


async def media_file(request):
    media_id = request.path_params["media_id"]
    with db.open_db() as conn:
        media = db.get_media(conn, media_id)
    if not media:
        return err("图片不存在", 404)
    path = media.get("thumb_path") or ""
    if not path or not os.path.exists(path):
        return err("缩略图缺失", 404)
    return FileResponse(path, media_type="image/jpeg")


async def delete_media(request):
    media_id = request.path_params["media_id"]
    with db.open_db() as conn:
        if not db.delete_media(conn, media_id):
            return err("图片不存在", 404)
    return ok({"deleted": media_id})


async def chat(request):
    try:
        body = await request.json()
    except Exception:
        return err("请求体必须是 JSON")
    text = str(body.get("text") or "").strip()
    media_id = str(body.get("media_id") or "").strip() or None
    if not text and not media_id:
        return err("text 不能为空")
    llm = request.app.state.llm
    session_hint = str(body.get("session_id") or "").strip()
    if media_id:
        resolved = await run_in_threadpool(try_bind_from_message, session_hint, media_id, text, llm)
    else:
        resolved = await run_in_threadpool(resolve_answer, session_hint, text, llm)
    session_id, messages = prepare_turn(
        text, session_hint, media_id,
        bool(body.get("no_context")), resolved,
    )

    try:
        reply = await run_in_threadpool(llm.chat, messages)
    except LLMError as exc:
        return err(str(exc), 502)

    with db.open_db() as conn:
        db.add_message(conn, session_id, "assistant", reply)

    maybe_open_question(session_id, media_id)
    return ok({"reply": reply, "session_id": session_id, "llm": llm.name})


async def chat_stream(request):
    try:
        body = await request.json()
    except Exception:
        return err("请求体必须是 JSON")
    text = str(body.get("text") or "").strip()
    media_id = str(body.get("media_id") or "").strip() or None
    if not text and not media_id:
        return err("text 不能为空")
    llm = request.app.state.llm
    session_hint = str(body.get("session_id") or "").strip()
    if media_id:
        resolved = await run_in_threadpool(try_bind_from_message, session_hint, media_id, text, llm)
    else:
        resolved = await run_in_threadpool(resolve_answer, session_hint, text, llm)
    session_id, messages = prepare_turn(
        text, session_hint, media_id,
        bool(body.get("no_context")), resolved,
    )

    # 同步生成器由 Starlette 放进线程池迭代，不会卡住事件循环。
    def produce():
        parts = []
        try:
            for delta in llm.stream(messages):
                parts.append(delta)
                yield sse({"delta": delta})
        except LLMError as exc:
            yield sse({"error": str(exc)})
            return
        except Exception as exc:  # 断流、解析异常等
            yield sse({"error": "生成中断：%s" % exc})
            return

        reply = "".join(parts)
        with db.open_db() as conn:
            db.add_message(conn, session_id, "assistant", reply)
        maybe_open_question(session_id, media_id)
        yield sse({"done": True, "session_id": session_id, "reply": reply})

    return StreamingResponse(
        produce(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def history(request):
    session_id = (request.query_params.get("session_id") or "").strip()
    if not session_id:
        return err("缺少 session_id")
    with db.open_db() as conn:
        if not db.session_exists(conn, session_id):
            return err("会话不存在", 404)
        items = db.list_messages(conn, session_id, limit=200)
    return ok(items)


async def reset(request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    session_id = str(body.get("session_id") or "").strip()
    if not session_id:
        return err("缺少 session_id")
    with db.open_db() as conn:
        removed = db.purge_session(conn, session_id)
    return ok({"reset": True, "session_id": session_id, "media_removed": removed})


async def people(request):
    if request.method == "POST":
        try:
            body = await request.json()
        except Exception:
            return err("请求体必须是 JSON")
        name = str(body.get("name") or "").strip()
        if not name:
            return err("name 不能为空")
        relation = str(body.get("relation") or "").strip()
        with db.open_db() as conn:
            person_id = db.create_person(conn, name, relation)
            person = db.get_person(conn, person_id)
        return ok(person)
    with db.open_db() as conn:
        return ok(db.list_people(conn))


async def person_item(request):
    person_id = request.path_params["person_id"]
    with db.open_db() as conn:
        if not db.get_person(conn, person_id):
            return err("人物不存在", 404)
        db.delete_person(conn, person_id)
    return ok({"deleted": person_id})


async def media_observations(request):
    media_id = request.path_params["media_id"]
    with db.open_db() as conn:
        if not db.get_media(conn, media_id):
            return err("图片不存在", 404)
        rows = db.list_observations(conn, media_id)
        out = []
        for row in rows:
            person = db.get_person(conn, row["person_id"]) if row.get("person_id") else None
            out.append({
                "id": row["id"],
                "face_index": row["face_index"],
                "status": row["status"],
                "person_id": row.get("person_id"),
                "person_name": person["name"] if person else None,
                "bbox": json.loads(row.get("bbox") or "[]"),
            })
    return ok(out)


async def observation_action(request):
    observation_id = request.path_params["observation_id"]
    action = request.path_params["action"]
    if action not in ("confirm", "reject"):
        return err("未知动作", 404)

    try:
        body = await request.json()
    except Exception:
        body = {}

    with db.open_db() as conn:
        observation = db.get_observation(conn, observation_id)
        if not observation:
            return err("观测不存在", 404)

        if action == "reject":
            db.decide_observation(conn, observation_id, "rejected", None)
            return ok({"observation_id": observation_id, "status": "rejected"})

        if observation["status"] != "pending":
            return err("这条观测已经处理过了（%s）" % observation["status"], 409)

        person_id = str(body.get("person_id") or "").strip()
        if person_id:
            person = db.get_person(conn, person_id)
            if not person or person.get("status") == "deleted":
                return err("人物不存在", 404)
        else:
            name = str(body.get("name") or "").strip()
            if not name:
                return err("需要 person_id，或者提供一个 name")
            person_id = db.create_person(
                conn, name, str(body.get("relation") or "").strip()
            )

        db.decide_observation(conn, observation_id, "confirmed", person_id)
        db.add_assertion(
            conn, person_id, "appears_in",
            media_id=observation["media_id"], observation_id=observation_id,
        )
        person = db.get_person(conn, person_id)

    return ok({"observation_id": observation_id, "person": person})


async def add_face(request):
    """给某个人加一张参考脸：检测 → 编码 → 存进 face 表。"""
    person_id = request.path_params["person_id"]
    with db.open_db() as conn:
        person = db.get_person(conn, person_id)
        if not person or person.get("status") == "deleted":
            return err("人物不存在", 404)

    try:
        form = await request.form()
    except Exception:
        return err("需要 multipart/form-data")
    upload = form.get("file")
    if upload is None or not getattr(upload, "filename", ""):
        return err("缺少 file 字段")
    raw = await upload.read()
    if not raw:
        return err("空文件")
    if len(raw) > MAX_UPLOAD:
        return err("图片太大（上限 10MB）", 413)

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
        image = flatten(ImageOps.exif_transpose(image))
    except Exception as exc:
        logger.warning("参考图解析失败：%s", exc)
        return err("图片无法解析，换一张试试")

    width, height = image.size
    digest = hashlib.sha256(raw).hexdigest()

    with db.open_db() as conn:
        media_id, _ = store_media(conn, image, digest, width, height)
        observations = db.list_observations(conn, media_id)
        if not observations:
            return err("这张图里没检测到人脸", 422)

        face = observations[0]
        vector = json.loads(face["embedding"]) if face.get("embedding") else None
        if not vector:
            try:
                vector = identity.embed(image, json.loads(face.get("bbox") or "{}"))
            except Exception as exc:
                logger.warning("参考图编码失败：%s", exc)
                return err("这张图没能算出特征", 500)
            db.set_observation_embedding(conn, face["id"], vector)

        db.decide_observation(conn, face["id"], "confirmed", person_id)
        db.add_assertion(conn, person_id, "appears_in",
                         media_id=media_id, observation_id=face["id"])
        face_id = db.add_face(conn, person_id, media_id, face["id"], vector,
                              identity.ENCODER_VERSION)
        count = len(db.list_faces(conn, person_id))

    return ok({
        "face_id": face_id,
        "media_id": media_id,
        "person_id": person_id,
        "reference_count": count,
    })


async def match_media(request):
    """拿这张图的第一张脸，去和所有参考脸比一遍。"""
    media_id = request.path_params["media_id"]
    with db.open_db() as conn:
        if not db.get_media(conn, media_id):
            return err("图片不存在", 404)
        observations = db.list_observations(conn, media_id)
        faces = db.all_faces(conn)
        people = {person["id"]: person["name"] for person in db.list_people(conn)}

    if not observations:
        return err("这张图里没有脸", 422)

    vector = None
    for observation in observations:
        if observation.get("embedding"):
            vector = json.loads(observation["embedding"])
            break
    if not vector:
        return err("这张图还没有特征", 409)

    ranked = identity.match(vector, faces, top_k=3)
    for item in ranked:
        item["name"] = people.get(item["person_id"], "")
    return ok({
        "media_id": media_id,
        "candidates": ranked,
        "reference_faces": len(faces),
    })


async def add_fact(request):
    person_id = request.path_params["person_id"]
    try:
        body = await request.json()
    except Exception:
        return err("请求体必须是 JSON")
    text = str(body.get("text") or "").strip()
    if not text:
        return err("text 不能为空")
    with db.open_db() as conn:
        if not db.get_person(conn, person_id):
            return err("人物不存在", 404)
        for item in db.list_assertions(conn, person_id):
            if item.get("kind") == "fact" and item.get("text") == text:
                return ok({"id": item["id"], "person_id": person_id,
                           "text": text, "duplicate": True})
        assertion_id = db.add_assertion(conn, person_id, "fact", text=text)
    return ok({"id": assertion_id, "person_id": person_id, "text": text})


def create_app():
    app = Starlette(routes=[
        Route("/", index),
        Route("/api/health", health),
        Route("/api/sessions", sessions, methods=["GET", "POST"]),
        Route("/api/sessions/{session_id}", session_item, methods=["DELETE"]),
        Route("/api/media", upload_media, methods=["POST"]),
        Route("/api/media/{media_id}", media_file),
        Route("/api/media/{media_id}", delete_media, methods=["DELETE"]),
        Route("/api/media/{media_id}/match", match_media),
        Route("/api/media/{media_id}/observations", media_observations),
        Route("/api/people", people, methods=["GET", "POST"]),
        Route("/api/people/{person_id}", person_item, methods=["DELETE"]),
        Route("/api/people/{person_id}/faces", add_face, methods=["POST"]),
        Route("/api/people/{person_id}/facts", add_fact, methods=["POST"]),
        Route("/api/observations/{observation_id}/{action}", observation_action, methods=["POST"]),
        Route("/api/chat", chat, methods=["POST"]),
        Route("/api/chat/stream", chat_stream, methods=["POST"]),
        Route("/api/history", history),
        Route("/api/reset", reset, methods=["POST"]),
        Mount("/static", StaticFiles(directory=WEB)),
    ])
    app.state.llm = get_llm()
    return app


app = create_app()


def serve():
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    host = os.environ.get("IDMEM_HOST") or "127.0.0.1"
    port = int(os.environ.get("IDMEM_PORT") or "8900")
    uvicorn.run(app, host=host, port=port, log_level="info")
