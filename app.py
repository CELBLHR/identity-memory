# -*- coding: utf-8 -*-
"""人物身份记忆 · 最小 chatbot 载体。

运行：
    python app.py            # 默认 http://127.0.0.1:8899

边界（刻意保持）：
- identity.py 只做"图 → 身份向量"，对话层拿不到 embedding/原图；
- 对话层只拿到 person_id / name / confidence；
- 当前回复是规则模板，用来验证"身份注入上下文"的链路，不是真 LLM。
"""
import json
import os
import sys

import uvicorn
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

import identity
import store

BASE = os.path.dirname(os.path.abspath(__file__))


def ok(data):
    return JSONResponse({"ok": True, "data": data})


def err(message, status=400):
    return JSONResponse({"ok": False, "error": message}, status_code=status)


async def index(request):
    return FileResponse(os.path.join(BASE, "static", "index.html"))


async def api_people(request):
    if request.method == "DELETE":
        person_id = request.path_params.get("person_id") if "person_id" in request.path_params else ""
        if person_id:
            store.delete_person(person_id)
            return ok({"deleted": person_id})
    people = store.list_people()
    for person in people:
        person["sample_count"] = len(person.get("embeddings") or [])
        person["embeddings"] = []
    return ok(people)


async def api_register(request):
    form = await request.form()
    name = str(form.get("name") or "").strip()
    relation = str(form.get("relation") or "").strip()
    uploads = form.getlist("files")
    if not name:
        return err("请填写称呼")
    if not uploads:
        return err("至少上传一张参考图")
    embeddings = []
    for upload in uploads:
        content = await upload.read()
        if not content:
            continue
        try:
            embeddings.append(identity.embed(content))
        except Exception as exc:
            return err("图片无法解析：%s" % exc)
    if not embeddings:
        return err("没有可用的参考图")
    person_id = store.add_person(name, relation, embeddings)
    return ok({"person_id": person_id, "name": name, "sample_count": len(embeddings)})


async def api_chat(request):
    form = await request.form()
    text = str(form.get("text") or "").strip()
    upload = form.get("image")
    identity_result = None
    if upload is not None and getattr(upload, "filename", ""):
        content = await upload.read()
        if content:
            people = store.list_people()
            identity_result = identity.identify(content, people)
    reply = build_reply(text, identity_result)
    store.add_message("user", text, {"identity": identity_result, "has_image": bool(upload)})
    store.add_message("assistant", reply, {"identity": identity_result})
    return ok({"reply": reply, "identity": identity_result})


def build_reply(text, identity_result):
    """规则回复：故意写得简单，重点是把身份上下文读进回复。"""
    if identity_result:
        top = identity_result.get("top") or {}
        if identity_result.get("identified"):
            name = top.get("name") or "这位"
            score = top.get("score")
            if text:
                return ("我记得这是%s（相似度 %.2f）。你刚才说：“%s”。"
                        "如果接下来接入真实模型，这里会把 person_id=%s 作为上下文传进去。"
                        % (name, score, text, top.get("person_id")))
            return ("我记得这是%s（相似度 %.2f）。你想聊点什么？"
                    % (name, score))
        candidates = identity_result.get("matches") or []
        if candidates:
            names = "、".join(item["name"] for item in candidates[:2])
            return ("这张照片我不太确定是谁（最像的是%s，但相似度只有 %.2f，低于阈值 %.2f）。"
                    "能告诉我这是谁吗？" % (names, candidates[0]["score"],
                                      identity_result.get("threshold")))
        return "这张照片我还不认识。这是谁呀？想先注册的话，去左边「人物注册」加一下。"
    if text:
        return ("（规则回复）我收到了：“%s”。目前没有图片，也没有可用的身份上下文；"
                "接入真实模型后，这里会结合会话历史回复。" % text)
    return "发一句话或一张照片试试。"


async def api_history(request):
    return ok(store.list_messages())


async def api_reset(request):
    store.reset_messages()
    return ok({"reset": True})


app = Starlette(routes=[
    Route("/", index),
    Route("/api/people", api_people, methods=["GET"]),
    Route("/api/people/{person_id}", api_people, methods=["DELETE"]),
    Route("/api/register", api_register, methods=["POST"]),
    Route("/api/chat", api_chat, methods=["POST"]),
    Route("/api/history", api_history),
    Route("/api/reset", api_reset, methods=["POST"]),
    Mount("/static", StaticFiles(directory=os.path.join(BASE, "static"))),
])


if __name__ == "__main__":
    store.init()
    uvicorn.run(app, host="127.0.0.1", port=8899, log_level="info")
