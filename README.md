# 人物身份记忆 · 最小 Chatbot Demo

研究课题：**多轮带图的对话里，智能体如何“记得谁是谁”**。

这个 demo 刻意把三件事分开，验证一个核心架构判断：

```
图 → 身份编码器 → person_id + 置信度 → 对话上下文（只拿 ID，不拿 embedding/原图）
```

## 运行

```powershell
cd F:\实习\回声云象\research\identity-memory
F:\miniconda3\envs\ai-eval-platform\python.exe app.py
# 打开 http://127.0.0.1:8899
```

依赖：Starlette + Uvicorn + Pillow（ai-eval-platform 环境已具备）。

## 目录

| 文件 | 作用 |
|---|---|
| `app.py` | HTTP 边界：注册人物、聊天、历史 |
| `identity.py` | 图 → 身份向量；1:N 检索；阈值判定 |
| `store.py` | SQLite：人物注册表 + 聊天记录 |
| `static/index.html` | 单页 UI：左注册、右聊天 |

## 现在能验证什么

1. 注册人物（多张参考图）→ 存 embedding；
2. 发图 → 返回 top-3 候选、相似度、是否越阈值；
3. 阈值内 → 回复里带上“我记得这是 X”；
4. 阈值外 → 明确说“不确定/不认识”，不硬认；
5. 对话历史保留识别结果，便于回看。

## 刻意留的占位

| 位置 | 现状 | 生产替换 |
|---|---|---|
| `identity.embed` | 灰度 32×32 缩略图（只能区分外观差异大的图） | ArcFace / AdaFace / InsightFace |
| `identity.detect_faces` | 整张图当一张脸 | SCRFD / RetinaFace |
| 回复生成 | 规则模板 | 真实 LLM，把 `person_id + name + confidence` 注入上下文 |
| 存储 | SQLite + JSON | 向量库（FAISS/pgvector）+ 人物表 |

## 下一步研究方向

- 换真编码器，做跨年龄/遮挡/多脸测试；
- 阈值策略：FAR/FRR、陌生人拒识；
- 对话注入格式：结构化 `photoPeople` vs 自然语言；
- 评测集：同一人物多张图 + 多轮问答，衡量“身份召回”与“误认率”；
- 隐私：生物特征单独同意、可删除、embedding 加密。

> 当前编码器不具备真实人脸识别能力，结论只对“链路/阈值/注入格式”有效，不对识别精度下结论。
