# -*- coding: utf-8 -*-
"""LLM 客户端：DeepSeek（OpenAI 兼容）+ mock 兜底。

约定：上层只调用 `LLM.chat(messages)` 或 `LLM.stream(messages)`，不关心是哪家模型。
没有配置 key 时自动走 mock，保证服务永远起得来、UI 永远能点。
"""
import base64
import json
import os
import time
import urllib.error
import urllib.request

DESCRIBE_PROMPT = "用一句话描述这张图里有什么（场景、物体、一眼能看出的人），不要猜身份。40 字以内。"

# 上限给足：只按实际产出的 token 计费，抬高上限只是不再被截断。
# deepseek-flash 是推理模型，reasoning tokens 也算输出，120 会被吃光。
MAX_TOKENS_CHAT = 2000
MAX_TOKENS_DESCRIBE = 2000


def image_part(data, mime="image/jpeg"):
    """把图片字节包成 OpenAI 兼容的 image_url 片段。"""
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, encoded)}}


class LLMError(RuntimeError):
    """调用外部模型失败，消息会直接展示给用户。"""


class LLM:
    name = "base"
    model = ""

    def chat(self, messages):
        raise NotImplementedError

    def stream(self, messages):
        """逐段产出文本。默认实现把 chat() 切成小块。"""
        text = self.chat(messages)
        for index in range(0, len(text), 4):
            yield text[index:index + 4]

    def describe(self, image_bytes, prompt=None):
        """看图说一句话。默认实现交给子类。"""
        raise NotImplementedError


class MockLLM(LLM):
    name = "mock"
    model = "mock"

    def chat(self, messages):
        last = ""
        for item in reversed(messages):
            if item.get("role") == "user":
                last = item.get("content") or ""
                break
        snippet = last.strip().replace("\n", " ")[:120]
        return (
            "（当前是 mock 回复：服务链路通了，但没配置 DEEPSEEK_API_KEY。）\n"
            "你刚才说的是：「%s」\n"
            "配上 key 重启后，这里就是真模型的回答。" % snippet
        )

    def stream(self, messages):
        text = self.chat(messages)
        for index in range(0, len(text), 4):
            yield text[index:index + 4]
            time.sleep(0.02)

    def describe(self, image_bytes, prompt=None):
        return "（mock：没有接模型，看不到这张图）"


class DeepSeekLLM(LLM):
    name = "deepseek"

    def __init__(self, api_key, base_url="https://api.deepseek.com",
                 model="deepseek-chat", timeout=60):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _request(self, payload):
        return urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.api_key,
                "Accept": "text/event-stream",
            },
            method="POST",
        )

    def _open(self, payload):
        last = None
        for attempt in range(3):
            try:
                return urllib.request.urlopen(self._request(payload), timeout=self.timeout)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                hint = {
                    401: "API Key 无效",
                    402: "账户余额不足",
                    429: "触发限流",
                }.get(exc.code, "调用失败")
                raise LLMError("%s（HTTP %s）：%s" % (hint, exc.code, detail))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = exc
                reason = getattr(exc, "reason", exc)
                time.sleep(1.2)
        raise LLMError("连不上 DeepSeek：%s" % last)

    def chat(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": MAX_TOKENS_CHAT,
            "stream": False,
        }
        with self._open(payload) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("返回格式不符合预期：%s" % json.dumps(data)[:300])

    def stream(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": MAX_TOKENS_CHAT,
            "stream": True,
        }
        with self._open(payload) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except ValueError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content")
                if delta:
                    yield delta


    def describe(self, image_bytes, prompt=None):
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system",
                 "content": "你是图片描述助手。只描述看得见的内容，不确定就说不确定。"},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt or DESCRIBE_PROMPT},
                    image_part(image_bytes),
                ]},
            ],
            "temperature": 0.3,
            "max_tokens": MAX_TOKENS_DESCRIBE,
            "stream": False,
        }
        with self._open(payload) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        try:
            choice = data["choices"][0]
            content = (choice["message"].get("content") or "").strip()
            reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError):
            raise LLMError("描述返回格式不符合预期")
        if not content:
            raise LLMError("描述为空（finish_reason=%s）" % reason)
        return content


def get_llm():
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        return MockLLM()
    return DeepSeekLLM(
        api_key=key,
        base_url=os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
        model=os.environ.get("DEEPSEEK_MODEL") or "deepseek-chat",
    )
