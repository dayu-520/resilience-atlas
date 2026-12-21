# 韧性云图 2.0 · Resilience Atlas

> 面向城市规划、空间地理与科研团队的一体化开源协作平台：融合 **GIS 空间数据共享与专业制图**、**高可信学术文献 RAG 与表格/公式/OCR 解析**、**CiteSpace 风格文献计量与知识图谱** 以及 **多角色科研资产治理**。

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%7C%20Python%203.12%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/Frontend-React%2019%20%7C%20TypeScript%20%7C%20Leaflet-61DAFB?logo=react)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL%2016%20%7C%20PostGIS%20%7C%20pgvector-336791?logo=postgresql)](https://postgis.net/)
[![LangGraph](https://img.shields.io/badge/RAG%20Orchestration-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![Docker Compose](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED?logo=docker)](https://docs.docker.com/compose/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 目录

- [为什么做韧性云图](#为什么做韧性云图)
- [整体架构](#整体架构)
- [高可信学术 RAG 全链路设计](#高可信学术-rag-全链路设计)
- [核心功能模块](#核心功能模块)
- [零厂商绑定的模型接入与降级策略](#零厂商绑定的模型接入与降级策略)
- [快速开始（Docker Compose）](#快速开始docker-compose)
- [环境变量说明](#环境变量说明)
- [项目结构](#项目结构)
- [本地开发与验证](#本地开发与验证)
- [安全建议与开源协议](#安全建议与开源协议)

---

## 为什么做韧性云图

规划院、高校课题组与空间研究团队日常工作往往被割裂在多个孤立工具中：桌面 GIS 管理图层、本地文件夹散落 PDF 规范与论文、通用问答工具既看不懂复杂表格与公式，又无法追溯原文页码，更难以在团队内统一做权限与审核治理。

**韧性云图 2.0** 将空间数据资产与科研文献知识库整合进同一套私有化 Web 工作台，并重点攻克学术与工程标准类 RAG 的四大难题：

1. **PDF 复杂表格与公式失真**：内置有框表 / 学术三线表 / 无框对齐表三级恢复、合并单元格与多级表头展开、透明位图比较符（`≥` / `≤`）还原、跨页续表关联、插图高分裁切、本地离线 RapidOCR 与按需公式 LaTeX 转写。
2. **多文献对比串行与自由转抄幻觉**：检索阶段保留各文献独立证据与表格行列轴索引；针对直接查表请求提供**零幻觉原值直出通道**，绕过模型自由复述直接输出带页码与表号的源表对照。
3. **数值、单位与限定条件核验缺失**：在服务端内置零额外模型开销的**确定性证据核验器**，对照冻结证据逐条核查 `[n]` 引用编号、数值与归一化单位、比较符（`≥` / `≤` / `不得低于` / `不超过`）及否定逻辑。
4. **多角色权限与分析快照越界**：地图图层、文献检索、历史追问、知识图谱、共现网络与主题弦图执行统一的工作室/角色/审核状态可见性过滤。

---

## 整体架构

```mermaid
flowchart TB
    subgraph Web["Web 工作台 (frontend/ · React 19 + TypeScript + Leaflet + Zustand)"]
        MapUI["空间制图画布\n矢量/栅格渲染 · 色带图例 · 行政区识别 · 本地 IndexedDB 模式"]
        LitUI["沉浸式文献工作室\n流式溯源问答 · 语义表格/KaTeX 渲染 · 引用卡片 · 原文阅读器"]
        VizUI["科研可视化分析\n知识图谱 · CiteSpace 共现聚类 · 主题弦图"]
        GovUI["团队与治理面板\n工作室/课题管理 · 审核中心 · 平台管理后台"]
    end

    subgraph API["FastAPI 异步服务 (backend/ · Python 3.12+)"]
        Routers["模块化路由层\nauth / workspaces / projects / datasets / literature / review / admin"]
        GeoEngine["GIS 空间数据引擎\nGeoPandas · Rasterio · COG 预览 · WGS-84/GCJ-02 多格式导出"]
        ParseEngine["文档解析与入库队列\nPostgreSQL 持久队列 · PyMuPDF · RapidOCR · 表格/图表/公式提取"]
        RagEngine["LangGraph 自纠错 RAG 引擎\n改写守卫 · 三路路由 · BM25/表格/向量融合 · 查表直出 · 确定性核验"]
        AnalyticEngine["图谱与文献计量引擎\nNetworkX · Louvain 聚类 · Dunning LLR · 轮廓系数 · 作用域快照"]
    end

    subgraph Storage["基础设施层 (Docker Compose 私有化部署)"]
        PG[("PostgreSQL 16\nPostGIS + pgvector + pg_trgm")]
        MinIO[("MinIO\nS3 兼容对象存储")]
    end

    subgraph Models["可插拔标准 HTTP 模型层（纯 httpx · 零 SDK 绑定）"]
        LLM["对话模型 /chat/completions\nDeepSeek · 硅基流动 · 阿里云百炼 · Ollama · vLLM"]
        Emb["可选向量模型 /embeddings\nBGE-M3 · Ollama · TEI 等（留空走本地词法）"]
        Rerank["可选精排模型 /rerank\nBGE-Reranker · Jina · Cohere（留空走内置精排）"]
        VLM["可选多模态 VLM / 外部解析\n公式转 LaTeX · 云端 OCR · MinerU / Docling"]
    end

    Web -->|REST / SSE| Routers
    Routers --> GeoEngine & ParseEngine & RagEngine & AnalyticEngine
    GeoEngine & ParseEngine & RagEngine & AnalyticEngine --> PG & MinIO
    RagEngine & AnalyticEngine -.-> LLM
    ParseEngine & RagEngine -.-> Emb & Rerank
    ParseEngine -.-> VLM
```

> 更详细的组件拓扑、存储对象路径、权限模型与 REST/SSE 接口清参见 [系统架构与数据流](docs/architecture.md)。

---

## 高可信学术 RAG 全链路设计

韧性云图的文献 RAG 并非简单的“切块 + 向量检索 + 拼 Prompt”，而是由 **离线结构化解析入库** 与 **在线 7 节点 LangGraph 自纠错问答** 两大部分组成。详细实现细节请参阅 [学术 RAG 全链路设计文档](docs/rag-pipeline.md)。

### 1. 文档入库与多模态解析链路

```mermaid
flowchart LR
    Upload["上传 PDF / DOCX / MD / TXT"] --> Dedup["SHA-256 同工作区去重"]
    Dedup --> Queue["PostgreSQL 持久队列\n(行锁异步消费 · 崩溃自动恢复)"]
    Queue --> Convert["多引擎格式转换"]
    Convert --> Clean["8 维工业级文本清洗\n断词修复 · 排版净化 · 参考文献去噪"]
    Convert --> Tables["PDF/Word 表格恢复\n有框 / 三线 / 无框 · 合并格 · ≥/≤ 位图还原 · 跨页续表"]
    Convert --> FigForm["插图裁切与公式增强\n图题关联 · PUA 符号解码 · 可选按页转 LaTeX"]
    Convert --> OCR["双引擎扫描件 OCR\n默认免费本地 RapidOCR · 可选云端 VLM 回退"]
    Clean & Tables & FigForm & OCR --> MD["标准结构化 Markdown\n(保留页码、章节与图表锚点)"]
    MD --> Chunk["文档类型感知父子切片\nParent 宽上下文 + Child 精确召回\n表格按行切分并复写表题/表头/表注"]
    Chunk --> Index["持久化索引\nPostgreSQL + 可选 pgvector HNSW\n+ 进程内版本化 BM25 / TableIndex 分片"]
```

### 2. 在线问答：LangGraph 7 节点自纠错状态机

```mermaid
flowchart TB
    Start(["用户提问 + 会话历史 + 课题/文献范围"]) --> Rewrite["1. rewrite 节点\n多轮追问改写 + 约束保护守卫\n(强制保留书名、表号、条款号与范围约束)"]
    Rewrite --> Route["2. route 节点（三路意图路由）\n• hybrid：常规双路混合检索\n• decompose：对比/综述类多子查询拆分\n• kg：机制/关系类问题叠加知识图谱上下文"]
    Route --> Retrieve["3. retrieve 节点（权限过滤 + 多路召回）\n• 词法路：版本化 BM25 分片 + TableIndex 行列轴匹配\n• 向量路（可选）：pgvector HNSW 余弦检索\n• 融合精排：加权 RRF + 可选 /rerank 或内置学术精排器"]
    Retrieve --> Grade["4. grade 节点（证据筛选与覆盖度评估）\n生成冻结 EvidenceBundle\n判定 sufficient / partial / insufficient 与 missing_slots"]

    Grade -->|"首轮得分低或槽位缺失"| Expand["5. expand 节点\n中英双语学术查询扩展\n(PaperQA2 风格跨语种补召回)"]
    Expand --> Retrieve

    Grade -->|"流式预检模式 (evidence)"| EndStream(["返回冻结证据包供 SSE 流式生成"])
    Grade -->|"证据就绪 / 已达重试上限"| Generate["6. generate 节点"]

    subgraph GenPaths["双轨生成与优雅降级"]
        FastTable["零幻觉直接查表直出通道\n(明确查表且无待核标记 → 直接输出源表对照，不经模型转抄)"]
        LLMSyn["受控上下文综合生成\n(附带父子相邻窗口 + 强制 [n] 引用标注)"]
        Fallback["无 LLM_API_KEY 优雅降级\n(extracts_only：返回精准原文章节与页码摘录)"]
    end

    Generate --> GenPaths --> Check["7. citation_check 节点（确定性零模型核验）\n核验 [n] 引用边界 · 数值与归一化单位 · 比较符/否定词 · 原表行一致性\n输出 answer_status / claims / missing_slots / citation_issues"]
    Check --> Done(["返回结构化答案、引用卡片与原文定位"])
```

---

## 核心功能模块

### 1. GIS 空间数据共享与制图工作台
- **多格式空间入库**：支持 **Shapefile ZIP、GeoJSON、GeoTIFF** 单个或批量上传；自动提取坐标系与 EPSG 补全、统一投影规范化、数值/文本/日期字段统计，并对栅格数据自动构建 **COG（Cloud Optimized GeoTIFF）** 预览。
- **专业制图可视化**：内置高德路网、ArcGIS 卫星影像、CARTO 深/浅色底图；支持矢量单色 / 唯一值 / 分级渲染、栅格连续 / 分段渲染、Chroma-js 色带定制、悬浮图层目录（TOC）、实时图例与 PostGIS 行政区双击空间识别。
- **标准化多格式导出**：支持将矢量导出为 **GeoJSON、GeoPackage（`.gpkg`）、带 UTF-8 `.cpg` 的 Shapefile ZIP（防 QGIS/ArcGIS 中文乱码）、带 WKT 的 CSV**，栅格导出为 **GeoTIFF**；默认 WGS-84，按需支持 **GCJ-02** 坐标转换。
- **纯本地离线工作模式**：支持基于浏览器 **IndexedDB（localforage）** 的本地工作台模式，无需登录服务端即可快速预览和制图。

### 2. 学术文献工作室、表格/公式呈现与可溯源问答
- **沉浸式文献管理与阅读**：支持批量上传、SHA-256 自动去重、课题分组、原件替换、按自定义参数重新切片、在线 Markdown 阅读器（支持语义表格横向滚动与 KaTeX 数学公式渲染）及原件下载。
- **可交互溯源体验**：基于 SSE 后台解耦流式会话（断开重连不丢任务），回答内嵌 `[n]` 引用标签，点击可展开引用卡片、高亮命中表格/摘录并一键跳转原文对应页码；插图支持缩略图与高分原图预览。

### 3. 知识图谱、CiteSpace 风格文献计量与主题弦图
- **领域知识图谱**：面向规划与地理科研内置 7 类实体体系（`研究概念/理论`、`评价指标`、`研究方法/空间模型`、`地理区域/案例地`、`空间数据源`、`政策/规划策略`、`灾害/风险因子`）；采用宏窗口切片打包降低调用成本，兼容推理模型的 `<think>` 标签剥离与截断 JSON 恢复。
- **关键词共现网络**：内置 C-value 学术短语抽取、规范编号/地名/机构噪声过滤、中英双语概念桥接、**Louvain 社区聚类与模块度 $Q$**、4 级核心-边缘 PageRank 分层，以及 **CiteSpace 风格的 Dunning LLR（对数似然比）聚类命名与加权轮廓系数 $S$**。
- **主题弦图与作用域快照**：交互式展示主题-术语共现关系与底层原文证据；所有图谱与计量分析均按「账号权限 + 课题 + 排除列表 + 语料指纹」进行快照隔离与版本校验，并在语料变动时自动失效重算。

### 4. 多角色科研团队治理与平台后台
- **工作室三级角色**：
  - `owner`（工作室管理员）：成员入驻审批、数据与文献审核队列、全库切片维护与资产治理；
  - `editor`（研究员）：上传并共享空间数据与文献，调整共享图层样式，管理个人资产；
  - `viewer`（只读查看者）：浏览共享地图、检索与问答文献、查看分析图谱及下载已过审资产。
- **平台管理员后台**：通过 `PLATFORM_ADMIN_USERNAME` 指定，提供全局用户管理、工作室与成员治理、存储概览与 RAG 遥测指标监控。

---

## 零厂商绑定的模型接入与降级策略

> **说明**：本项目后端**不依赖 OpenAI，也未安装 `openai` SDK**。所有模型调用均由 [`backend/app/llm.py`](backend/app/llm.py) 和 [`backend/app/rag/fusion.py`](backend/app/rag/fusion.py) 通过纯 `httpx` 异步连接池直接请求标准 REST JSON 接口（`/chat/completions`、`/embeddings`、`/rerank`）。你可以自由接入 **DeepSeek、硅基流动（SiliconFlow）、阿里云百炼（DashScope）、本地部署的 Ollama / vLLM / TEI / BGE-Reranker** 等任意兼容标准 HTTP 协议的模型服务，无任何厂商锁定。

系统支持按预算和内网合规要求**渐进式配置，每一层未配置时都能优雅降级**：

| 部署档位 | 需要配置的 Key | 系统实际能力 |
| --- | --- | --- |
| **零外网 / 零 API 档** | 全部留空 | 完整 GIS 地图平台 + 本地免费 RapidOCR 扫描件识别 + PDF/Word 表格解析 + 版本化 BM25 与表格行列检索 + 文献计量/共现分析；问答自动降级为「原文章节/页码精准摘录模式」 |
| **轻量推荐档（最常用）** | 仅配置 `LLM_*`（如 DeepSeek 或本地 Ollama） | 开启完整 LangGraph 自纠错 RAG 问答、多轮追问改写、直接查表直出、确定性引用/数值核验与知识图谱构建；检索由内置 BM25 + 学术精排器驱动 |
| **高精度混合检索档** | `LLM_*` + `EMBEDDING_*` + `RERANK_*`（如硅基流动 Qwen3 / DeepSeek + `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`） | 在上述能力基础上启用 **pgvector HNSW 语义 + BM25 词法 RRF 双路混合检索**与跨编码器精排，中英文跨语种与语义召回大幅提升 |
| **增强多模态档（可选）** | 按需追加 `FORMULA_VLM_*` / `OCR_VLM_*` / `DOC_PARSER_*` | 密集数学公式页按需转写标准 LaTeX、云端视觉 OCR（自动回退本地 RapidOCR），或接入外部 MinerU / Docling 高精度解析网关 |

---

## 快速开始（Docker Compose）

### 环境要求
- Docker 24+ 与 Docker Compose v2+
- 建议可用内存 ≥ 4 GB（启用本地 RapidOCR 扫描件解析时更流畅）

### 1. 克隆仓库并准备环境变量

```bash
git clone https://github.com/dayu-520/resilience-atlas.git
cd resilience-atlas
cp .env.example .env
```

编辑 `.env` 文件：
1. 修改 `POSTGRES_PASSWORD`、`MINIO_ROOT_PASSWORD` 与 `JWT_SECRET` 为高强度随机值；
2. 按需填入你的模型服务地址与密钥（例如 DeepSeek、硅基流动、阿里云百炼或本地 Ollama），若仅体验本地检索与 GIS 功能可先留空。

### 2. 启动全栈服务

```bash
docker compose up --build -d
```

首次启动会自动初始化 PostgreSQL（PostGIS + pgvector + pg_trgm 扩展）、MinIO 对象存储、FastAPI 后端与 Nginx 前端容器。

### 3. （可选）初始化行政区划底表

如需在地图画布中使用双击空间识别行政区划功能，执行一次底表导入：

```bash
docker compose exec api python3 scripts/seed_admin_regions.py
```

### 4. 访问平台

| 服务入口 | 默认地址 |
| --- | --- |
| **平台 Web 工作台** | http://localhost:8080 |
| **FastAPI 接口文档（Swagger UI）** | http://localhost:8000/docs |
| **服务健康检查** | http://localhost:8080/api/health |
| **MinIO 对象存储控制台** | http://localhost:9001 |

---

## 环境变量说明

完整配置模板与注释见 [`.env.example`](.env.example)：

| 变量组 | 关键变量 | 说明 |
| --- | --- | --- |
| **基础与安全** | `POSTGRES_*`, `MINIO_ROOT_*`, `JWT_SECRET`, `PLATFORM_ADMIN_USERNAME` | 数据库、对象存储、登录签名密钥与平台管理员用户名 |
| **对话大模型** | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_TIMEOUT_SECONDS` | 标准 `/chat/completions` 接口配置（适配 DeepSeek、硅基流动、阿里云百炼、Ollama、vLLM 等） |
| **向量模型（可选）** | `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | 标准 `/embeddings` 接口配置，默认 1024 维；留空自动走内置词法检索 |
| **精排模型（可选）** | `RERANK_BASE_URL`, `RERANK_API_KEY`, `RERANK_MODEL` | 标准 `/rerank` 接口配置；留空自动走内置学术多信号精排器 |
| **公式增强（可选）** | `FORMULA_PARSER_MODE`, `FORMULA_VLM_BASE_URL`, `FORMULA_VLM_API_KEY`, `FORMULA_VLM_MODEL` | 仅对检测到密集公式/私有区符号的 PDF 页按需转写 LaTeX |
| **扫描件 OCR 与队列** | `INGEST_WORKERS`, `OCR_ENGINE_MODE`, `OCR_VLM_*` | 默认 `OCR_ENGINE_MODE=local`（本地 CPU RapidOCR，零 API 费用）；支持 `auto` 云端优先自动回退本地 |
| **外部解析网关（可选）** | `DOC_PARSER_PROVIDER`, `DOC_PARSER_BASE_URL`, `DOC_PARSER_API_KEY` | 可选 `builtin`（默认）\| `mineru` \| `docling` |

---

## 项目结构

```text
.
├── frontend/                       # React 19 + TypeScript + Vite 7 + Leaflet 工作台
│   ├── src/components/             # 地图画布、图层/样式/数据/审核/管理面板、沉浸式文献问答、知识图谱、共现网络、主题弦图、语义表格与 KaTeX 渲染
│   ├── src/lib/                    # API 客户端、IndexedDB 本地仓库、坐标系转换、地图样式与色带、Markdown 表格解析
│   └── src/styles/                 # 模块化界面样式体系
├── backend/                        # FastAPI 异步后端（Python 3.12+）
│   ├── app/
│   │   ├── rag/                    # LangGraph 编排、追问改写、查询计划、BM25/TableIndex、RRF 融合、作用域控制、查表直出、确定性核验与评测指标
│   │   ├── routers/                # auth / workspaces / projects / datasets / literature / review / admin
│   │   ├── services/               # GIS 导出、坐标转换、PDF/Word 表格恢复、插图裁切、公式增强、RapidOCR、持久队列、知识图谱、CiteSpace 指标与主题弦图
│   │   ├── llm.py                  # 零 SDK 绑定的纯 httpx 异步模型客户端与流式/工具调用容错层
│   │   └── ingestion.py            # 空间矢量/栅格入库、投影规范化与 COG 预览生成
│   ├── scripts/                    # 行政区初始化、栅格预览重建、检索压测、RAG 离线评测与盲评工具
│   └── tests/                      # 覆盖 RAG、表格解析、公式/OCR、图谱、共现、权限隔离与安全性的测试套件
├── infra/                          # PostGIS + pgvector 定制 PostgreSQL 镜像与初始化 SQL
├── examples/                       # 示例 GeoJSON 空间数据与合成文献 RAG 离线评测夹具
├── docs/
│   ├── architecture.md             # 系统架构、存储模型、权限体系与 API 概览
│   └── rag-pipeline.md             # 学术 RAG 全链路与表格/核验工程设计详解
├── .env.example                    # 环境变量安全模板
├── docker-compose.yml              # 全栈容器编排
└── LICENSE                         # MIT 开源协议
```

---

## 本地开发与验证

### 前端（pnpm）

```bash
cd frontend
pnpm install
pnpm test
pnpm run lint
pnpm run build
```

### 后端（Python 3.12+）

```bash
cd backend
python -m compileall -q app scripts tests
pytest -q
```

### 离线 RAG 检索与核验回归（合成样例，不依赖真实私有库）

```bash
cd backend
python -m scripts.check_research_examples
```

---

## 安全建议与开源协议

- **密钥隔离**：`.env`、`.env.*`（`.env.example` 除外）、私钥（`*.key` / `*.pem`）、数据库备份（`*.dump`）及本地运行数据目录（`backend/data/`）均已被 `.gitignore` 忽略，请勿提交真实密钥或未脱敏业务数据。
- **生产部署**：对外暴露服务前，务必更换 `.env` 中的 `POSTGRES_PASSWORD`、`MINIO_ROOT_PASSWORD` 和 `JWT_SECRET`，并按实际域名收敛 `CORS_ORIGINS`；若处理内部涉密或非公开资料，建议全部对接内网自建模型服务（如 Ollama / vLLM + 本地 BGE 向量/精排 + 本地 RapidOCR）。
- **开源协议**：本项目基于 [MIT License](LICENSE) 开源。
