# idmem

身份归档内核：让「谁」成为系统里的一等公民。

当前版本 **v0.5a（真检测）**：真实 Haar 人脸检测 + 图片理解 + 会话/观测/人物落库；**编码器仍占位，还不会认人**。

## 跑起来

```powershell
cd F:\实习\回声云象\research\identity-memory\idmem
F:\miniconda3\envs\ai-eval-platform\python.exe -m idmem
# http://127.0.0.1:8900
```

没配 key 也能跑，会自动走 mock 回复（页面上会显示 `mock · 未配置 key`）。

配 key（PowerShell，只对当前窗口生效）：

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
F:\miniconda3\envs\ai-eval-platform\python.exe -m idmem
```

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 空 | 空则走 mock |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | 兼容 OpenAI 协议 |
| `DEEPSEEK_MODEL` | `deepseek-chat` | |
| `IDMEM_PORT` | `8900` | |
| `IDMEM_HOST` | `127.0.0.1` | |
| `IDMEM_DB` | `idmem/data/idmem.db` | 删掉即重置 |

## 人设（可选）

默认是**通用助手**。要加人设，二选一：

- 把 `persona.example.txt` 复制成 `persona.txt`，改文字；
- 或设环境变量 `IDMEM_PERSONA="你是……"`。

人设是额外一条 system 消息，不影响图片理解与身份注入。

## 接口（v0.4.1）

```
GET    /api/health                  # 服务状态与当前 LLM
GET    /api/sessions                # 会话列表（含消息数、最后一句）
POST   /api/sessions                # 新建会话 -> {id, title}
DELETE /api/sessions/{id}           # 删会话，消息一起删
POST   /api/media                   # multipart file -> {media_id, face_count, deduped}
GET    /api/media/{id}              # 缩略图
DELETE /api/media/{id}              # 删图：观测、断言、消息引用、缩略图一起清
GET    /api/media/{id}/observations # 这张图的观测
GET    /api/people                  # 人物列表
POST   /api/people                  # {name, relation} -> person
DELETE /api/people/{id}             # 软删：撤销断言，观测退回 pending
POST   /api/observations/{id}/confirm   # {person_id} 或 {name, relation}
POST   /api/observations/{id}/reject
POST   /api/chat                    # {session_id?, text, media_id?} -> {reply, session_id}
POST   /api/chat/stream             # 同上，SSE：data:{"delta"} … data:{"done",session_id,reply}
GET    /api/history?session_id=     # 消息列表
POST   /api/reset                   # {session_id}，等价于删该会话
```

## 结构

```
idmem/
├── idmem/
│   ├── db.py         # SQLite：五张表已建好，v0.1 只用 message
│   ├── models.py     # person / media / observation / assertion / message
│   ├── llm.py        # DeepSeek + mock，上层只认 chat(messages)
│   ├── context.py    # 身份上下文的接缝，v0.1 恒返回空
│   ├── server.py     # Starlette
│   └── web/index.html
└── data/idmem.db     # 运行时生成
```

## v0.1 明确没有

- 图片上传、人脸检测、观测记录；
- 确认 / 撤销 / 删除；
- 档案页。

这些是 v0.2、v0.3 的事。设计见上级目录 `SCOPE.md`。
