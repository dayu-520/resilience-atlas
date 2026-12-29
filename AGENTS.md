# AGENTS.md — 韧性云图 2.0 (Resilience Atlas)

> 本文件为仓库级 Agent 常驻规范（自动加载，需在架构、命令或红线变更时主动维护）。

## 1. 项目定位与技术栈

面向城乡规划学习、科研文献知识库与小组协作的一体化 Web 平台：
- **前端 (`frontend/`)**：React 19, TypeScript, Vite 7, Leaflet, Turf.js, Proj4, Zustand, KaTeX, Vitest（包管理：`pnpm`）
- **后端 (`backend/`)**：Python 3.12+, FastAPI, SQLAlchemy Async, PostgreSQL 16 (PostGIS + pgvector), MinIO, PyMuPDF, RapidOCR, LangGraph, NetworkX, Pytest
- **模型接入 (`backend/app/llm.py`)**：纯 `httpx` 异步 REST 客户端，按需对接 `/chat/completions`、`/embeddings`、`/rerank` 并支持零 API 离线降级。

## 2. 核心目录地图

- `backend/app/rag/`：RAG 核心链路
  - `query_plan.py`：约束保护改写、意图识别、多文献子查询拆分、双语扩展
  - `scope.py`：工作区/课题/角色/审核状态权限边界
  - `lexical.py`, `lexical_index.py`, `fusion.py`：BM25 + TableIndex + pgvector 混合检索与 RRF/精排
  - `evidence.py`, `table_answer.py`：冻结证据包 `EvidenceBundle`、行列单元格定位与零幻觉查表直出
  - `graph.py`：LangGraph 7 节点编排与 SSE 流式准备
  - `verify_answer.py`：确定性引用、数值、单位、比较符、极性与原表归属核验
  - `evaluation.py`：评测指标、LLM-as-Judge、BadCase 归因、JSON/CSV 持久化与 A/B 对比
- `backend/scripts/`：评测与运维脚本（`evaluate_rag.py`, `review_rag.py`, `audit_pdf_tables.py`, `benchmark_*.py`）
- `backend/eval_datasets/` & `examples/evaluation/`：在线/离线评测题集与合成语料
- `backend/eval_runs/`：历史评测结果快照（JSON/CSV）
- `backend/tests/`：后端单元与回归测试套件
- `frontend/src/`：地图与文献工作台组件、样式引擎与前端单测
- `docs/`：详细设计文档（按需读取，勿重复抄写进本文件）

## 3. 本地验证与评测命令

> **Windows 环境注意**：后端命令请优先使用 `backend\.venv\Scripts\python.exe`，避免全局 `pytest.exe` 的 DLL 冲突。

### 后端检查与测试（在 `backend/` 目录下）
```powershell
.\.venv\Scripts\python.exe -m compileall -q app scripts tests
.\.venv\Scripts\python.exe -m pytest -q
```

### RAG 离线评测与对比（在 `backend/` 目录下）
```powershell
# 离线冒烟评测（R01-R10，零外部 API）
.\.venv\Scripts\python.exe -B -m scripts.evaluate_rag --mode lexical_expand

# 指定离线题集、核验器探针与发版门禁并保存快照
.\.venv\Scripts\python.exe -B -m scripts.evaluate_rag --mode lexical_expand --dataset ..\examples\evaluation\complex_l1_l4.jsonl --verifier-probe --gate-profile offline_regression --baseline eval_runs\baseline-complex-l1-l4.json --fail-on-gate --save --run-id candidate-complex-l1-l4

# Baseline vs Candidate 回归对比
.\.venv\Scripts\python.exe -B -m scripts.evaluate_rag --compare eval_runs\baseline-complex-l1-l4.json eval_runs\candidate-complex-l1-l4.json

# 本地盲评包生成与汇总
.\.venv\Scripts\python.exe -B -m scripts.review_rag prepare eval_runs\run.json eval_runs\blind-review
```

### 前端检查与构建（在 `frontend/` 目录下）
```powershell
pnpm test
pnpm run lint
pnpm run build
```

## 4. 工程与安全红线

1. **密钥与敏感数据**：严禁读取并外泄或提交 `.env`、真实 API Key、私钥及未脱敏业务数据；配置变更示例只改 `.env.example`。
2. **权限隔离零越界**：所有检索、追问历史、知识图谱、共现网络、主题弦图与分析快照必须严格遵守 `workspace_id`、`project_id`、`review_status` 与 `scope_doc_ids` 过滤。
3. **高可信核验不降级**：
   - 不得绕过 `verify_answer_against_evidence` 或在存在 `citation_issues` 时将结果标为已核验；
   - 同步问答与 SSE 流式路径必须共用同一套冻结证据 `EvidenceBundle` 与状态判定；
   - 不允许将「未检索到表」静默改写为「原文无表」。
4. **评测纪律**：
   - 计分时不得把无法定位的预期证据锚点静默剔除分母；
   - 不得破坏既有回归题集（`questions.jsonl`、`phase2.jsonl`、`low_altitude_*.jsonl`、`table_framework_live.jsonl`）；
   - 任何检索、提示词或核验器改动，必须提供可复现的 Baseline vs Candidate 对比数据及新增回归测试。

## 5. 按需参考文档

- 系统架构与接口：`docs/architecture.md`
- RAG 全链路设计：`docs/rag-pipeline.md`
- 核验器设计：`docs/RAG-Verification.md`
- 评测体系与迭代手册：`docs/RAG-Evaluation-System.md`
- 人工盲评规范：`docs/RAG-Review.md`
- 落地评估记录：`docs/平台与RAG落地评估-2026-12-19.md`
