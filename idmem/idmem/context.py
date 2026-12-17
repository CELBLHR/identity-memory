# -*- coding: utf-8 -*-
"""上下文装配：把这一轮值得让模型知道的东西算出来。

两件事分开：
- 存：caption 身份中立，观测记「谁在哪」，断言记「确认了」；
- 拼：每次读的时候合并成一句话，所以删人、改认之后立刻生效。
"""
import json

from . import db


def _bbox_x(observation):
    try:
        box = json.loads(observation.get("bbox") or "{}")
        return float(box.get("x", 0))
    except Exception:
        return 0.0


def position_of(bbox, width, height):
    """把框翻成「左下角、最靠前那个」这种话，够模型指人就行。"""
    if not width or not height:
        return ""
    x, y = bbox.get("x", 0), bbox.get("y", 0)
    w, h = bbox.get("w", 0), bbox.get("h", 0)
    cx = (x + w / 2) / width
    cy = (y + h / 2) / height
    area = (w * h) / (width * height)

    horiz = "左" if cx < 0.33 else ("右" if cx > 0.67 else "中")
    vert = "上" if cy < 0.33 else ("下" if cy > 0.67 else "中")

    if horiz == "中" and vert == "中":
        where = "画面中间"
    elif horiz == "中":
        where = "中间偏%s" % vert
    elif vert == "中":
        where = "%s边" % horiz
    else:
        where = "%s%s方" % (horiz, vert)

    if area >= 0.05:
        size = "最靠前那个"
    elif area >= 0.02:
        size = "中等大小那个"
    else:
        size = "比较小的那个"
    return "%s、%s" % (where, size)


def confidence_of(score):
    """把相似度翻成三档：认得 / 应该是 / 拿不准。"""
    try:
        score = float(score or 0)
    except Exception:
        score = 0.0
    if score >= 0.70:
        return "high"
    if score >= 0.55:
        return "medium"
    return "low"


def media_view(conn, media_id):
    """一张图当前的样子：认得的、拿不准的、眼生的、没来得及看的。"""
    media = db.get_media(conn, media_id)
    if not media:
        return None

    observations = db.list_observations(conn, media_id)
    width = media.get("width") or 0
    height = media.get("height") or 0
    people = []
    candidates = []
    unknown = 0
    ignored = 0
    seen = set()

    for observation in observations:
        status = observation.get("status")
        if status == "ignored":
            ignored += 1
            continue

        person_id = observation.get("person_id")
        person = db.get_person(conn, person_id) if person_id else None
        if person and person.get("status") == "deleted":
            person = None

        try:
            box = json.loads(observation.get("bbox") or "{}")
        except Exception:
            box = {}

        if status == "confirmed" and person:
            if person_id in seen:
                continue
            seen.add(person_id)
            people.append({
                "person_id": person_id,
                "name": person["name"],
                "relation": person.get("relation") or "",
                "x": float(box.get("x", 0)),
                "position": position_of(box, width, height),
            })
        elif status == "pending" and person:
            candidates.append({
                "person_id": person_id,
                "name": person["name"],
                "score": observation.get("score") or 0.0,
                "level": confidence_of(observation.get("score")),
                "position": position_of(box, width, height),
            })
        else:
            unknown += 1

    people.sort(key=lambda item: item["x"])

    return {
        "media_id": media_id,
        "caption": (media.get("caption") or "").strip(),
        "people": people,
        "candidates": candidates,
        "unknown": unknown,
        "ignored": ignored,
        "face_count": len(people) + len(candidates) + unknown,
        "pending": sum(1 for item in observations if item.get("status") == "pending"),
    }


def label(view):
    """把一张图渲染成给人看（也当历史占位）的一句话。"""
    if not view:
        return "[图片]"

    parts = []
    if view["people"]:
        parts.append("图里是" + "、".join(person["name"] for person in view["people"]))
    elif view.get("candidates"):
        parts.append("图里可能是%s" % view["candidates"][0]["name"])

    if view["unknown"]:
        parts.append("还有 %d 个人没认出来" % view["unknown"])
    if view.get("ignored"):
        parts.append("另有 %d 个人没看" % view["ignored"])

    if view["caption"]:
        parts.append(view["caption"])

    return "；".join(parts) or "[图片]"


def _last_media_id(conn, session_id):
    """本会话最近一张带图的用户消息，用于纯文字轮次延续身份。"""
    rows = conn.execute(
        "SELECT meta FROM message WHERE session_id=? ORDER BY id DESC LIMIT 30",
        (session_id,),
    ).fetchall()
    for row in rows:
        try:
            meta = json.loads(row["meta"] or "{}")
        except Exception:
            continue
        media_id = meta.get("media_id")
        if media_id:
            return media_id
    return None


def build_context(session_id, text, media_id=None):
    context = {"people": [], "media": []}
    current = bool(media_id)

    with db.open_db() as conn:
        if not media_id:
            media_id = _last_media_id(conn, session_id)
        if not media_id:
            return context

        view = media_view(conn, media_id)
        if not view:
            return context

        for person in view["people"]:
            facts = [
                item["text"] for item in db.list_assertions(conn, person["person_id"])
                if item.get("kind") == "fact" and item.get("text")
            ]
            context["people"].append({
                "person_id": person["person_id"],
                "name": person["name"],
                "relation": person["relation"],
                "confirmed": True,
                "position": person.get("position") or "",
                "facts": facts[:2],
            })

        for candidate in view["candidates"]:
            if any(p["person_id"] == candidate["person_id"] for p in context["people"]):
                continue
            context["people"].append({
                "person_id": candidate["person_id"],
                "name": candidate["name"],
                "relation": "",
                "confirmed": False,
                "position": candidate.get("position") or "",
                "score": candidate["score"],
                "level": candidate.get("level") or "low",
                "facts": [],
            })

        question = db.get_open_question(conn, session_id)
        if question:
            observation = db.get_observation(conn, question["observation_id"])
            if observation and observation.get("status") == "pending":
                try:
                    box = json.loads(observation.get("bbox") or "{}")
                except Exception:
                    box = {}
                source = db.get_media(conn, observation["media_id"]) or {}
                candidate_person = (
                    db.get_person(conn, observation["person_id"])
                    if observation.get("person_id") else None
                )
                context["question"] = {
                    "position": position_of(box, source.get("width") or 0, source.get("height") or 0),
                    "candidate": candidate_person["name"] if candidate_person else "",
                }

    context["media"].append({
        "media_id": media_id,
        "current": current,
        "face_count": view["face_count"],
        "people": [person["name"] for person in view["people"]],
        "candidates": [candidate["name"] for candidate in view["candidates"]],
        "unknown": view["unknown"],
        "ignored": view["ignored"],
    })
    return context


def _candidate_phrase(candidate):
    name = candidate.get("name", "?")
    level = candidate.get("level")
    if level == "high":
        return "你认得，是%s" % name
    if level == "medium":
        return "应该是%s" % name
    return "你拿不准是不是%s" % name


def render(context):
    """把上下文渲染成一段 system 提示；没有可说的内容返回 None。

    写给模型的是「记忆」，不是系统日志：
    - 说「没认出来」，不说「不认识」——后者是我们替它下的结论；
    - 说「拿不准」，不说「可能是」——后者会被当成半个事实；
    - 多人时给位置，不给总人数——我们数不准，报数只会和画面冲突。
    """
    people = context.get("people") or []
    media = context.get("media") or []
    if not people and not media:
        return None

    confirmed = [person for person in people if person.get("confirmed")]
    candidates = [person for person in people if not person.get("confirmed")]

    lines = ["【你记得的事】"]
    for item in media:
        count = item.get("face_count") or 0
        where = "这张照片" if item.get("current") else "刚才那张照片"

        if count == 1 and len(confirmed) == 1:
            lines.append("- %s里是%s。" % (where, confirmed[0]["name"]))
        elif count == 1 and candidates:
            lines.append("- %s里这个人，%s。" % (where, _candidate_phrase(candidates[0])))
        elif count == 1:
            lines.append("- %s里有个人，你看着眼生。" % where)
        else:
            for person in confirmed:
                position = person.get("position") or "其中一位"
                lines.append("- %s，是%s。" % (position, person["name"]))
            for candidate in candidates:
                position = candidate.get("position") or "其中一位"
                lines.append("- %s，%s。" % (position, _candidate_phrase(candidate)))
            if item.get("unknown"):
                lines.append("- 其他几位你没认出来，别猜；要是聊到，可以顺口问一句是谁。")

    question = context.get("question")
    if question:
        where = question.get("position") or "照片里"
        lines.append("- 你刚问了%s那个人是谁，还没听到回答。等对方说。" % where)

    for person in confirmed:
        facts = person.get("facts") or []
        if facts:
            lines.append("- %s：%s。" % (person["name"], "；".join(facts)))

    return "\n".join(lines)
