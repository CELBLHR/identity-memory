# BRIEF · 人物身份记忆研究（新会话从这里开始）

> 工作目录：`F:\实习\回声云象\research\identity-memory`
> 建立：2026-12-03。这是一个独立研究目录，不属于 `project/` 下三个仓库。
> 范围与边界见 `SCOPE.md`；工作节奏见 `AGENTS.local.md`。

## 研究问题

多轮带图的对话里，智能体如何“记得谁是谁”：

- 图里的人是谁（身份识别），
- 以前聊过这个人什么（事实记忆），
- 两者怎么结合进对话上下文，且不把 embedding/原图塞给模型。

## 已实现（最小 chatbot 载体）

```
图 → identity.embed → 1:N 检索 → person_id + confidence → 对话层只拿结构化身份 → 规则回复
```

| 文件 | 作用 |
|---|---|
| `app.py` | Starlette：`/api/register`、`/api/chat`、`/api/people`、`/api/history`、`/api/reset` |
| `identity.py` | 图片编码、1:N 余弦检索、阈值判定（`UNKNOWN_THRESHOLD`） |
| `store.py` | SQLite：人物表（多张参考图 embeddings）+ 消息表 |
| `static/index.html` | 单页 UI：左注册、右聊天 |
| `data/demo.db` | 运行数据（可随时删） |

运行：

```powershell
cd F:\实习\回声云象\research\identity-memory
F:\miniconda3\envs\ai-eval-platform\python.exe app.py
# http://127.0.0.1:8899
```

## 已验证（仅链路，不含识别能力）

- **注意**：`data/demo.db` 里的演示数据是脚本一次性灌入的（6 次写入落在同一秒），
  参考原图未保存；且「妈妈」与「爸爸」向量相似度 0.9777 **高于阈值 0.97**，
  说明该阈值在占位编码器下没有区分度。结论只到「HTTP/SQLite/阈值分支/身份注入能串起来」。
- 注册人物（多张参考图）→ 存 embedding；
- 发图 → top-3 候选 + 相似度 + 是否越阈值；
- 越阈值 → 回复“我记得这是 X”；低于阈值 → 明确“不确定/不认识”并反问；
- 对话历史保存识别结果（SQLite），刷新可回看；
- 截图：`demo.png`。

## 关键设计约束（不要破坏）

1. **身份与对话分离**：对话层只拿 `person_id/name/confidence`，不拿 embedding、不拿原图；
2. **低置信必须拒识/反问**，不能 top-1 硬认；
3. **多参考图**：同一人物多张图取最大相似度（后续可换多模板/均值）；
4. **可替换编码器**：`identity.embed` 和 `identity.detect_faces` 是唯一替换点。

## 当前是占位实现（必须说清楚）

- 编码器：16×16 RGB 缩略图，只能区分外观差异大的图，**不具备真实人脸识别能力**；
- 检测：整张图当一张脸；
- 回复：规则模板，不是 LLM；
- 因此现有结论只对“链路/阈值/注入格式”有效，**不对识别精度下结论**。

## 待验证方向（按优先级）

1. 换真编码器（InsightFace/ArcFace，不训练），测跨年龄/遮挡/多脸；
2. 建小评测集：同一人物多张图 + 多轮问答，统计 rank-1、陌生人拒识率、误认率；
3. 注入格式对比：结构化 `photoPeople` vs 自然语言描述，看模型“记得谁是谁”的差异；
4. 多人物同图：一张照片两个人，验证身份绑定；
5. 接入真实 LLM（替换 `build_reply`），保留身份上下文注入。

## 已知风险

- 误认比不认更糟 → 阈值、拒识、反问策略优先；
- 人脸/声纹是敏感生物特征，需单独同意、可删除、embedding 加密；
- 真编码器模型升级会导致 embedding 漂移，需版本化。

## 参考

- ICM-Bench（身份中心长期记忆评测，arXiv 2609.04438）
- Parametric Multimodal User Memory（身份键与文本事实分离，arXiv 2608.28609）
- M3-Agent（实体中心多模态记忆，arXiv 2508.09736）
- PersonaVLM（长期个性化多模态记忆，arXiv 2604.13074）
- EgoMem（人脸+声纹身份记忆，arXiv 2509.11914）
