# 系统架构与数据流（韧性云图 2.0）

本文档介绍 **韧性云图 2.0（Resilience Atlas）** 的整体分层架构、前后端模块划分、数据存储与对象布局、多角色权限模型以及核心 REST / SSE 接口清单。关于学术文献解析与 RAG 问答链路的深入工程说明，请另见 [学术 RAG 全链路设计](rag-pipeline.md)。

---

## 1. 系统分层架构

```mermaid
flowchart TD
    subgraph Client["前端工作台 (frontend/)"]
        GIS["GIS 地图与制图"]
        Lit["文献与图谱工作室"]
        Gov["协作与管理后台"]
    end

    subgraph Server["FastAPI 后端 (backend/)"]
        Router["REST / SSE 路由层"]
        Core["GIS · 文档解析 · RAG · 图谱引擎"]
        Router --> Core
    end

    subgraph Infra["持久化与外部扩展"]
        PG[("PostgreSQL 16\nPostGIS + pgvector")]
        S3[("MinIO\n对象存储")]
        Model["可选 HTTP 模型服务\n(零 SDK 绑定)"]
    end

    GIS & Lit & Gov --> Router
    Core --> PG
    Core --> S3
    Core -.-> Model
```

### 核心模块职责

| 层次 | 关键文件 / 目录 | 职责说明 |
| --- | --- | --- |
| **前端 GIS 工作台** | `MapCanvas.tsx`, `LayerPanel.tsx`, `DataPanel.tsx`, `StylePanel.tsx`, `FloatingLegend.tsx`, `IdentifyCard.tsx`, `coordTransform.ts`, `mapStyles.ts`, `ramps.ts`, `localRepository.ts` | 矢量/栅格渲染、WGS-84/GCJ-02 自动纠偏、唯一值/分级/色带制图、动态图例、双击行政区识别、IndexedDB 本地离线工作台 |
| **前端文献与分析** | `LiteraturePanel.tsx`, `DocumentReaderModal.tsx`, `LiteratureAnswer.tsx`, `MarkdownTable.tsx`, `MathRenderer.tsx`, `KnowledgeGraphView.tsx`, `CooccurrenceView.tsx`, `TopicChordView.tsx`, `GraphInsightPanel.tsx`, `VizTypographyPanel.tsx` | 文献库管理、Markdown/PDF/切片三标签阅读器、流式溯源问答、语义表格与 KaTeX 公式渲染、动态类别图谱/共现/三模式弦图、AI 脉络洞察与分层排版控制 |
| **前端协作与治理** | `AuthScreen.tsx`, `TeamPanel.tsx`, `ReviewCenterPanel.tsx`, `PlatformAdminDashboard.tsx`, `SettingsPanel.tsx` | 注册/登录/入驻申请、工作室成员与资产管理、待审队列、独立平台管理员后台、双主题切换 |
| **后端空间引擎** | `ingestion.py`, `routers/datasets.py`, `services/dataset_export.py`, `services/coord_transform.py`, `scripts/seed_admin_regions.py` | Shapefile/GeoJSON/GeoTIFF 入库、EPSG 规范化、COG 预览、PostGIS 空间范围检索与行政区识别、WGS-84/GCJ-02 多格式导出 |
| **后端文献与分析** | `rag/*`, `services/markdown_converter.py`, `services/pdf_tables.py`, `services/ocr_engine.py`, `services/knowledge_graph.py`, `services/graph_ai.py`, `services/bibliometrics.py`, `services/topic_chord.py` | 异步入库队列、表格/图表/公式/OCR 解析、混合检索、LangGraph 问答与确定性核验、动态类别知识图谱、AI 精炼与洞察、CiteSpace 指标与三模式主题弦图 |

---

## 2. 数据存储与对象布局

系统将**结构化元数据、空间几何索引、向量索引**存入 PostgreSQL，将**大体积原始文件与派生产物**存入 MinIO（默认桶 `datasets`）。

### PostgreSQL 核心数据表

| 分组 | 数据表 | 核心字段与索引 |
| --- | --- | --- |
| **账号与工作室** | `users`, `blocked_users`, `workspaces`, `memberships`, `workspace_applications` | Argon2 密码哈希、账号封禁状态、工作室唯一 slug、成员三级角色、入驻申请审批流 |
| **课题与空间数据** | `research_projects`, `datasets`, `admin_regions` | 按 `scope`（`dataset` / `literature`）区分课题；`datasets.footprint` 与 `admin_regions.geom` 均建有 PostGIS **GiST 空间索引**；记录坐标系、字段统计、血缘 `lineage` 与共享 `style` |
| **学术文献与会话** | `documents`, `document_chunks`, `literature_sessions`, `literature_messages` | `documents.content_sha256` 去重哈希、`index_revision` 版本号、`ingest_job` 队列状态；`document_chunks` 存父子层级切片、页码/章节/图表信息及可选 `pgvector` 向量；会话消息持久化引用、核验结果与作用域快照 |
| **图谱与分析缓存** | `kg_entities`, `kg_relations`, `analysis_snapshots` | 语料自适应动态实体类别与关系溯源；按用户权限作用域与语料指纹隔离存储图谱/共现/弦图及 AI 洞察快照 |

### MinIO 对象路径约定
- 空间数据原件、矢量 GeoJSON 预览与栅格 COG 预览：`{workspace_id}/datasets/{dataset_id}/...`
- 学术文献原件、标准化 Markdown（`normalized.md`）与裁切插图：`{workspace_id}/documents/{document_id}/...`

---

## 3. 多角色权限与统一可见性模型

| 角色 | 空间数据与文献上传 | 可见范围 | 修改 / 删除权限 | 专属视图 |
| --- | --- | --- | --- | --- |
| **`owner`（工作室管理员）** | 自动 `approved` 进入共享库 | 工作室全部资产（含待审与驳回） | 全部资产 | 审核中心、成员入驻审批、按成员管理全库资产 |
| **`editor`（编辑者）** | 支持上传共享（兼容审核流） | 全部 `approved` 资产 + 本人提交资产 | 仅本人资产（可调整共享图层样式） | 成员工作台 |
| **`viewer`（查看者）** | 不可上传 | 仅 `approved` 共享资产 | 不可修改/删除 | 成员工作台 |
| **平台管理员** | 由 `PLATFORM_ADMIN_USERNAME` 指定 | 全局账号、工作室、存储与 RAG 指标 | 启停/删号、移出成员、转移工作室所有者 | 独立平台管理中心 |

**全链路权限一致性**：
- 空间数据列表、预览与导出接口均按工作室角色与 `review_status` 校验权限；
- 文献检索、问答、历史会话回放（`rag/scope.py`）与图谱/共现/主题弦图快照（`services/analysis_snapshots.py`）共用同一套可见性规则，防止未过审或已撤权内容泄漏。

---

## 4. 核心 API 端点清单

| 模块 | 方法与路径 | 说明 |
| --- | --- | --- |
| **认证与健康** | `GET /api/health`, `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me` | 健康检查、注册（支持新建或申请加入工作室）、登录与当前用户信息 |
| **工作室与成员** | `GET /api/workspaces`, `GET/POST /api/workspaces/{id}/members`, `GET/PATCH .../applications` | 工作室列表、成员邀请与角色维护、入驻申请审批 |
| **课题分组** | `GET/POST /api/workspaces/{id}/projects`, `PATCH/DELETE /api/projects/{id}` | 空间数据课题与文献课题增删改查 |
| **空间数据** | `GET/POST /api/workspaces/{id}/datasets`, `PATCH/DELETE /api/datasets/{id}`, `GET /api/datasets/{id}/preview`, `GET /api/datasets/{id}/download`, `GET /api/workspaces/{id}/identify` | 矢量/栅格入库、按 `bbox` 与课题筛选、样式保存、预览流、多格式多坐标系导出、行政区空间识别 |
| **文献管理** | `GET/POST /api/workspaces/{id}/documents`, `GET/PATCH/DELETE /api/documents/{id}`, `GET /api/documents/{id}/markdown`, `/chunks`, `/download`, `/preview`, `/figures/{fig_id}`, `POST /api/documents/{id}/rechunk` | 文献去重上传、Markdown/PDF/切片阅读、插图原图、重切与原件替换 |
| **检索与问答** | `POST /api/workspaces/{id}/literature/search`, `/literature/ask`, `POST .../literature/sessions/{sid}/ask/stream` | 混合检索、同步问答与解耦式后台 SSE 流式多轮问答 |
| **图谱与计量** | `GET/POST /api/workspaces/{id}/knowledge-graph`, `GET .../literature/cooccurrence`, `GET .../literature/topic-chord` | 领域知识图谱、CiteSpace 风格共现网络与主题弦图 |
| **审核与平台后台** | `GET /api/workspaces/{id}/review/queue`, `PATCH .../review/datasets/{id}`, `PATCH .../review/documents/{id}`, `GET /api/admin/overview`, `/api/admin/users`, `/api/admin/workspaces`, `/api/admin/datasets`, `/api/admin/rag-metrics` | 工作室审核队列与平台级全局治理接口 |
