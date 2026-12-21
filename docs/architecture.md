# 系统架构与数据流（v2.0：空间数据共享可视化 + 科研文献知识库工作台）

## 1. 组件拓扑

```mermaid
flowchart TB
    subgraph Client["Web 前端工作台 (frontend/)"]
        Map["全屏 Leaflet 地图画布 + 悬浮图层 TOC / 图例 / 空间识别"]
        Panels["右侧面板与沉浸式文献工作台\n图层 / 数据与课题 / 文献 RAG & 知识图谱 / 审核中心(管理员) / 成员 / 设置"]
        Panels <--> Map
    end

    subgraph API["FastAPI 后端 (backend/)"]
        Routers["模块化路由\nauth / workspaces / projects / datasets / literature / review / admin"]
        GeoSvc["空间数据入库与导出\nGeoPandas / Rasterio / COG / WGS-84 & GCJ-02 导出"]
        LitSvc["学术文献解析、混合 RAG 与知识图谱\nPyMuPDF / python-docx / LangGraph / NetworkX"]
    end

    subgraph Infra["Docker Compose 本地服务"]
        PG[("PostgreSQL 16\nPostGIS + pgvector + pg_trgm")]
        MinIO[("MinIO 对象存储")]
    end

    LLM(("外部 OpenAI 兼容 API\nLLM + 可选 Embedding / Rerank / 公式 VLM"))

    Client -->|REST / SSE| Routers
    LitSvc --> LLM
    Routers & GeoSvc & LitSvc --> PG & MinIO
```

---

## 2. 权限与入库审核模型（管理员视图 vs 成员视图）

| 角色 | 数据与文献上传 | 可见范围 | 修改/删除 | 专属视图 |
|---|---|---|---|---|
| **owner（工作室管理员）** | 自动 `approved` 直接入正式共享库 | 工作室全部资产（含待审核与已驳回） | 全部资产 | 顶栏 `管理员视图` + 审核管理与成员审批 |
| **editor（研究员）** | 当前默认直接通过，保留历史待审流程 | 全部 `approved` 资产 + **本人提交的**待审/驳回资产 | 仅本人资产（可调共享样式） | `成员视图` |
| **viewer（只读查看者）** | 不可上传 | 仅 `approved` 正式共享资产 | 不可修改/删除 | `成员视图` |

- 文献 RAG 检索与地图数据查询均遵循相同可见性约束，防止未过审数据污染其他成员的检索与展示结果。

---

## 3. 学术文献 RAG 与图谱链路

实际上传入口由 `backend/app/rag/ingestion.py` 调用 `services/markdown_converter.py`（含 PDF 表格识别、公式 LaTeX 转写与本地 RapidOCR 支持），将原文转换为结构化 Markdown，再生成父子层级切片。子块用于检索，父段和相邻段辅助阅读。`rag/fusion.py` 执行双语词法、可选向量与精排。`rag/graph.py` 与 `rag/table_answer.py` 负责追问改写、路由、证据筛选与回答，`rag/verify_answer.py` 对数值、引用与原表行进行核验。流式会话由 `routers/literature.py` 结合 `services/background_runs.py` 生成。知识图谱、共现网络与主题弦图分别由 `services/knowledge_graph.py`、`services/bibliometrics.py` 和 `services/topic_chord.py` 提供。

---

## 4. 核心 API 端点概览

| 类别 | 方法与路径 | 说明 |
|---|---|---|
| 空间数据 | `GET/POST /api/workspaces/{id}/datasets`, `GET /api/datasets/{id}/preview`, `/download`, `GET /api/workspaces/{id}/identify` | 数据上传、地图预览、多格式导出与行政区空间识别 |
| 课题分组 | `GET/POST /api/workspaces/{id}/projects`, `PATCH/DELETE /api/projects/{id}` | 课题/专题管理 |
| 文献管理 | `GET/POST /api/workspaces/{id}/documents`, `GET /api/documents/{id}/download`, `/markdown`, `/chunks` | 文献上传解析、在线阅读与切片维护 |
| 文献检索/问答 | `POST /api/workspaces/{id}/literature/search`, `/literature/ask`, `/literature/sessions/{id}/ask/stream` | 混合检索与流式可溯源问答 |
| 知识图谱/共现 | `GET/POST /api/workspaces/{id}/knowledge-graph`, `GET /api/workspaces/{id}/literature/cooccurrence` | 实体关系图谱与关键词共现网络 |
| 审核中心（管理员） | `GET /api/workspaces/{id}/review/queue`, `PATCH /review/datasets/{id}`, `PATCH /review/documents/{id}` | 待审队列与通过/驳回 |
