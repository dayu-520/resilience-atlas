# 系统架构与数据流（韧性云图 2.0）

本文档介绍 **韧性云图 2.0（Resilience Atlas）** 的整体组件拓扑、存储布局、多角色权限与可见性模型，以及核心 REST / SSE 接口设计。关于学术文献解析与 RAG 问答链路的深入说明，请另见 [学术 RAG 全链路设计](rag-pipeline.md)。

---

## 1. 组件拓扑

```mermaid
flowchart TB
    subgraph Client["Web 前端工作台 (frontend/)"]
        Map["Leaflet 地图画布\n矢量/栅格渲染 · 悬浮 TOC · 动态图例 · 空间识别"]
        Studio["沉浸式文献工作室\n流式问答 · 语义表格 · KaTeX 公式 · 引用卡片 · 原文阅读器"]
        Analytics["科研分析视图\n知识图谱 · CiteSpace 共现网络 · 主题弦图"]
        Admin["协同与治理面板\n课题管理 · 审核中心 · 成员管理 · 平台后台"]
        Map <--> Studio & Analytics & Admin
    end

    subgraph API["FastAPI 异步后端 (backend/)"]
        Routers["模块化路由\nauth / workspaces / projects / datasets / literature / review / admin"]
        GeoSvc["GIS 空间数据引擎\nGeoPandas · Rasterio · COG 预览 · WGS-84/GCJ-02 多格式导出"]
        ParseSvc["结构化文档解析与入库队列\nPostgreSQL 行锁持久队列 · PyMuPDF · RapidOCR · 表格/图表/公式"]
        RagSvc["LangGraph 自纠错 RAG 引擎\n追问守卫 · 三路路由 · BM25/TableIndex/pgvector · 查表直出 · 确定性核验"]
        KgSvc["知识图谱与文献计量\nNetworkX · Louvain · Dunning LLR · 轮廓系数 · 作用域快照"]
    end

    subgraph Infra["容器基础设施 (docker-compose.yml)"]
        PG[("PostgreSQL 16\nPostGIS + pgvector + pg_trgm")]
        MinIO[("MinIO 对象存储\nS3 兼容桶: datasets")]
    end

    Models(("可插拔标准 HTTP 模型层\n纯 httpx 异步连接池 · 零 SDK 绑定\n对话 / 可选向量 / 可选精排 / 可选视觉 VLM"))

    Client -->|REST / SSE| Routers
    Routers --> GeoSvc & ParseSvc & RagSvc & KgSvc
    GeoSvc & ParseSvc & RagSvc & KgSvc --> PG & MinIO
    ParseSvc & RagSvc & KgSvc -.-> Models
```

---

## 2. 数据存储与对象布局

系统采用 **PostgreSQL（结构化元数据 + PostGIS 空间索引 + pgvector 向量索引）** 与 **MinIO（大体积原件与派生产物）** 分离存储的设计：

### PostgreSQL 核心数据表
- **协同与治理**：`users`、`workspaces`、`workspace_members`、`workspace_applications`、`projects`（支持地图数据课题与文献课题分组）。
- **空间资产**：`datasets`（坐标系、空间包络框 `footprint`、字段元信息、统计摘要、渲染样式、审核状态）与 `admin_regions`（PostGIS 行政区划底表，支撑双击空间识别）。
- **学术文献与 RAG**：`documents`（含 `content_sha256` 去重哈希、`index_revision` 版本号、解析状态与审核状态）、`document_chunks`（父子层级切片、页码、章节、图表/表格元数据与可选 1024 维 `pgvector` HNSW 向量索引）、`literature_sessions` 与 `literature_messages`（多轮会话、引用与证据快照）。
- **科研分析与缓存**：`kg_entities`、`kg_relations`（知识图谱实体关系与溯源切片绑定）、`analysis_snapshots`（按权限作用域与语料指纹隔离的图谱/共现/主题弦图快照）。

### MinIO 对象存储路径约定（默认桶 `datasets`）
- 空间数据原件与 COG / GeoJSON 预览：`{workspace_id}/datasets/{dataset_id}/...`
- 学术文献原件、标准化 Markdown（`normalized.md`）与高分裁切插图：`{workspace_id}/documents/{document_id}/...`

---

## 3. 权限、审核与统一可见性模型

| 角色 | 空间数据与文献上传 | 可见范围 | 修改 / 删除 | 专属管理视图 |
| --- | --- | --- | --- | --- |
| **`owner`（工作室管理员）** | 自动 `approved` 直接入正式共享库 | 工作室全部资产（含待审核与已驳回） | 全部资产 | 审核中心、成员入驻审批、全库切片维护 |
| **`editor`（研究员）** | 支持上传共享（兼容审核工作流） | 全部 `approved` 资产 + **本人提交的**待审/驳回资产 | 仅本人资产（可调整共享图层样式） | 成员工作台 |
| **`viewer`（只读查看者）** | 不可上传 | 仅 `approved` 正式共享资产 | 不可修改/删除 | 成员工作台 |
| **平台管理员** | 由 `PLATFORM_ADMIN_USERNAME` 指定 | 全局用户、工作室与存储治理视图 | 用户启停、成员移出、所有者转移 | 平台治理后台 + RAG 遥测指标 |

**全出口统一权限隔离**：
- 文献检索与问答（`backend/app/rag/scope.py`）根据当前用户角色、工作室、课题、指定文献列表与审核状态构造统一 SQL 可见性条件；
- 历史会话回放对权限失效或已删文献的引用执行服务端遮蔽（`mask_unauthorized_citations`）；
- 知识图谱、关键词共现与主题弦图的语料加载与快照键（`backend/app/services/analysis_snapshots.py`）均绑定当前用户可见文献集合与语料指纹，语料变更或撤权时自动失效重算，防止跨角色数据串联。

---

## 4. 异步任务与容错机制

- **持久化入库队列**（`backend/app/services/ingest_queue.py`）：文献解析与向量化通过 PostgreSQL 行锁队列异步消费，Worker 异常退出时数据库自动释放锁并允许其他 Worker 接管恢复，避免文档永久卡死在解析中。
- **解耦式后台 SSE 流**（`backend/app/services/background_runs.py`）：流式文献问答任务与单次 HTTP 连接解耦，支持前端订阅实时进度事件并在长回答期间稳定完成核验与落库。
- **纯 HTTP 零绑定模型层**（`backend/app/llm.py`）：按事件循环复用 `httpx.AsyncClient` HTTP/1.1 Keep-Alive 连接池，支持开源推理模型的 `<think>` 标签剥离与 `<tool_call>` 容错解析；当外部模型不支持 `extra_body` / `response_format` 时自动降级重试。

---

## 5. 核心 API 端点概览

| 类别 | 方法与路径 | 说明 |
| --- | --- | --- |
| **认证与健康** | `GET /api/health`, `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me` | 健康检查、Argon2 密码注册登录与 JWT 鉴权 |
| **工作室与成员** | `GET /api/workspaces`, `GET /api/workspaces/{id}/members`, `POST .../invite`, `GET/PATCH .../applications` | 工作室切换、成员邀请与入驻审批 |
| **课题分组** | `GET/POST /api/workspaces/{id}/projects`, `PATCH/DELETE /api/projects/{id}` | 空间数据课题与文献课题管理 |
| **空间数据** | `GET/POST /api/workspaces/{id}/datasets`, `GET /api/datasets/{id}/preview`, `GET /api/datasets/{id}/download`, `GET /api/workspaces/{id}/identify` | 矢量/栅格入库、COG/GeoJSON 预览、多格式多坐标系导出与行政区识别 |
| **文献资产** | `GET/POST /api/workspaces/{id}/documents`, `GET /api/documents/{id}/markdown`, `/chunks`, `/download`, `/figures/{fig_id}`, `POST /api/documents/{id}/rechunk` | 文献去重上传、Markdown 阅读、切片检视/重切、插图原图与源文件替换 |
| **文献检索与问答** | `POST /api/workspaces/{id}/literature/search`, `/literature/ask`, `POST /api/workspaces/{id}/literature/sessions/{sid}/ask/stream` | 混合检索、同步问答与 SSE 流式可溯源多轮会话 |
| **图谱与文献计量** | `GET/POST /api/workspaces/{id}/knowledge-graph`, `GET .../literature/cooccurrence`, `GET .../literature/topic-chord` | 知识图谱构建/查询、CiteSpace 风格共现网络与主题弦图 |
| **审核与平台治理** | `GET /api/workspaces/{id}/review/queue`, `PATCH .../review/datasets/{id}`, `PATCH .../review/documents/{id}`, `GET /api/admin/overview`, `/api/admin/rag-metrics` | 资产审核队列、全局用户/工作室治理与 RAG 遥测指标 |
