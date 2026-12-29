# 韧性云图 2.0 · Resilience Atlas

> 面向**城乡规划专业学习与课题小组协作**的一体化开源 Web 平台：聚焦**空间资料与地图数据的共享与可视化制图**，并补充了**科研文献知识库、可溯源 RAG 问答、领域知识图谱与文献计量分析**等功能。

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%7C%20Python%203.12%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/Frontend-React%2019%20%7C%20TypeScript%20%7C%20Leaflet-61DAFB?logo=react)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL%2016%20%7C%20PostGIS%20%7C%20pgvector-336791?logo=postgresql)](https://postgis.net/)
[![Docker Compose](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED?logo=docker)](https://docs.docker.com/compose/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 项目简介

本项目主要面向**城乡规划专业学习、课程设计与课题小组协作**，把小组平时零散传阅的空间底图、矢量/栅格数据以及规划规范、学术论文沉淀到同一个浏览器工作台中：

- **小组空间数据共享与可视化**：支持多格式空间数据上传、课题分组、按行政区查找覆盖数据、在线专业专题制图、样式云端共享与标准化导出，同时保留无需登录的纯浏览器本地制图模式；
- **文献知识库与可溯源问答**：围绕同一课题管理 PDF / Word / Markdown 资料，提供结构化表格与公式解析、父子层级切片、混合检索、查表直出与确定性证据核验；
- **知识图谱与文献计量分析**：补充领域实体知识图谱、CiteSpace 风格关键词共现聚类与主题弦图，辅助梳理研究脉络与指标方法体系。

---

## 功能全景一览

| 模块 | 核心能力 |
| --- | --- |
| **1. 空间数据共享与可视化** | Shapefile ZIP / GeoJSON / GeoTIFF 上传入库、EPSG 补全与自动投影、COG 栅格预览、多底图 WGS-84/GCJ-02 实时纠偏、双击行政区发现数据、矢量单色/唯一值/分级渲染、规划用地与莫兰迪配色、16 套科研栅格色带、悬浮图例、样式云端共享、多格式导出、纯浏览器 IndexedDB 本地模式 |
| **2. 小组协作与治理后台** | 工作室创建与入驻审批、三级角色（管理员 / 编辑者 / 查看者）、数据与文献审核中心、独立平台管理中心（账号启停删号、跨工作室成员与管理员权限转移、全平台存储统计） |
| **3. 学术文献库与可溯源 RAG** | SHA-256 去重与持久队列、三标签阅读器（Markdown / PDF / 切片）、PDF 有框/三线/无框三级表格恢复与 `≥`/`≤` 位图还原、插图裁切、公式增强与本地免费 RapidOCR、五模板父子层级切片、BM25 + `TableIndex` + 可选向量混合检索、LangGraph 7 节点自纠错问答、零幻觉查表直出与确定性核验 |
| **4. 知识图谱与文献计量** | 语料自适应动态实体知识图谱（AI 自动归纳类别、宏窗口打包提速、二次 AI 精炼与碎片类别收敛）、CiteSpace 风格共现网络（AI 词表精炼、中英双语桥接、Dunning LLR 与轮廓系数 $S$）、三模式主题弦图（跨语种语义向量 / LDA / Louvain）、AI 图谱脉络与研究空白洞察、分层排版控制与作用域指纹快照 |

---

## 核心功能详解

### 1. 空间数据共享与可视化

围绕城乡规划日常使用的矢量与栅格数据，打通「上传入库 → 区域发现 → 在线制图 → 样式共享 → 多格式导出」全流程：

- **多格式入库与自动规范化**：支持拖拽批量上传 **Shapefile ZIP、GeoJSON、GeoTIFF**；后端自动解析点/线/面几何类型、属性字段（数值/文本/日期）与统计极值；缺失坐标系时支持手动指定 **EPSG 代码**并统一转换至 WGS-84；栅格数据自动构建 **COG（Cloud Optimized GeoTIFF）** 预览。
- **课题分组、地图发现与底图纠偏**：
  - 支持自定义颜色的数据课题与标签分类，可按关键词或地图当前视野（`bbox`）筛选，并查看字段结构、空间包络框与来源血缘（`lineage`）；
  - 内置高德路网/卫星、ArcGIS 卫星、CARTO 浅/深色底图，前端自动根据底图坐标系执行 **WGS-84 ↔ GCJ-02 实时纠偏**，避免国内底图偏移；
  - 基于 PostGIS 行政区划底表，**双击地图任意位置**即可高亮识别对应省/市/区县，并自动列出覆盖该区域的全部小组共享数据（右键清除高亮）。
- **专业制图样式与图层控制（TOC）**：
  - **图层管理**：支持多图层叠加、显隐切换、上下调整顺序、一键定位缩放、悬停高亮与点击弹窗查看完整属性表；
  - **矢量三模式渲染**：支持**单色**（填充/描边/线宽/虚线点划线/套色外框）、**唯一值分类**（自动推荐分类字段，内置**规划用地 `UrbanLanduse`**、**莫兰迪雅致 `MorandiAtlas`**、**暗夜流光**离散配色及 11 套渐变配色）、**数值分级**（分位数 / 等间隔 / 手动断点，2–12 级自由调整）；
  - **栅格专题渲染**：内置 16 套科研与规划色带（Viridis、Magma、Spectral、RdYlBu、ChampagneGold、AtlasOcean、AtlasEmber、AtlasMoss 等），支持连续/分段切换、色带反向与 NoData 透明处理；
  - **动态图例与样式共享**：实时生成悬浮图例；云端模式下调整好的配色可直接保存回数据集，小组成员加载同一图层自动复用统一制图风格。
- **标准化导出与本地离线模式**：
  - 矢量支持导出为 **GeoJSON、GeoPackage（`.gpkg`）、带 UTF-8 `.cpg` 防中文乱码的 Shapefile ZIP、带 WKT 几何列的 CSV**，栅格导出为 **GeoTIFF**（默认 WGS-84，支持一键转为 GCJ-02）；
  - 登录页支持免注册进入**纯浏览器本地模式**（基于 IndexedDB 存储），方便个人做课设或作业时离线快速可视化；界面支持**陶瓷浅白 / 曜石钛黑**双主题切换与可拖拽悬浮窗口布局。

---

### 2. 小组协作、审核治理与平台后台

支持从单个课程小组到多工作室教学/科研团队的权限隔离与治理：

- **工作室与入驻审批**：注册时输入新工作室名称可直接创建并成为管理员；输入已有工作室名则自动提交入驻申请，待管理员审批并分配角色；管理员也可按用户名直接邀请已注册成员。
- **三级成员角色与审核中心**：
  - **`owner`（工作室管理员）**：审批成员加入申请、审核待入库数据与文献、按成员筛选管理全库资产（支持在线预览、重切与删除）；
  - **`editor`（编辑者）**：上传并共享空间数据与文献、调整共享图层配色、管理本人提交资产；
  - **`viewer`（查看者）**：浏览共享地图与文献、使用问答与图谱分析、下载已过审资产。
  - 所有空间数据查询、文献检索、历史会话与图谱快照共用同一套权限与审核状态过滤规则。
- **独立平台管理中心**：由 `PLATFORM_ADMIN_USERNAME` 指定的全局管理员登录后进入专属后台，提供平台资源概览、账号停用/恢复/删除（删号时保留共享数据并安全转交）、跨工作室成员治理与管理员转移，以及全平台数据存储统计。

---

### 3. 学术文献库与高可信 RAG 链路

文献模块提供**溯源问答、文献库、知识图谱、共现网络、主题弦图**五个一体化视图，内置**Markdown 排版 / PDF 原件 / 切片结构**三标签阅读器（支持语义表格横向滚动与 KaTeX 公式渲染）。整个 RAG 链路针对规划规范、政策与学术论文经过多轮深度打磨：

#### （1）入库去重、多模态解析与精细化切片设计

- **去重与持久队列**：上传 PDF / DOCX / Markdown / TXT 时按字节级 `SHA-256` 同工作区自动去重；后台基于 **PostgreSQL 行锁持久队列**异步解析，进程意外退出自动释放锁并在重启后恢复，避免任务卡死。
- **8 维文本清洗与多模态要素恢复**：
  - **PDF 三级表格恢复**：按「有框表（线框网格）→ 学术三线表（横线布局）→ 无框对齐表（表题锚定）」依次探测并做重叠去重；完整还原合并单元格、多级表头路径与跨页续表；针对国内规范 PDF 常见的独立透明位图符号，通过墨迹模板精准恢复 `≥` / `≤` 比较符；遇到乱码或低置信表头自动附加待核标记（如 `unreadable_glyph`），防止静默错答。
  - **插图、公式与免费离线 OCR**：自动识别图题并高 DPI 裁切插图，关联正文中的“如图 N 所示”解释段；内置 MathType / Symbol 私有区字符解码，并支持对密集公式页按页按需调用视觉模型转写 LaTeX；扫描 PDF 默认采用 **100% 本地免费离线 RapidOCR（ONNX）**，也可配置云端视觉模型优先并自动回退本地。
- **五模板 + 统一语义单位的「父子层级切片」**：
  - **统一双语语义预算**：摒弃生硬字符数切分，统一按 `1 汉字 = 1 语义单位、1 英文词 = 1 语义单位` 计量（默认目标 ~350 单位、软上限 ~490 单位），让中英文文献都获得一致的高检索密度。
  - **五类文档自适应策略**（`paper` / `policy` / `standard` / `report` / `general`）：论文与标准自动剥离末尾参考文献/致谢噪声；政策与标准关闭普通滑窗重叠，改为按条款（`第 X 条` / 条文编号）完整切分，超长条款自动带条文主干拆分。
  - **原子块保护**：表格按行边界切分，长表分片时在**每个子块自动复写表题、表头与短表注**并记录 `table_id` 与行范围；`$$...$$` 展示公式作为原子块保护不被拆裂；插图生成独立 `figure` 子块并精准插回所属小节与页码之后。
  - **一章一唯一父块 + 双向检索扩展**：导读/摘要/前言合并为唯一 `文档导读` 父块，正文严格遵循 **1 章 = 1 唯一父块**（连续微型短条款如 `1 范围 — 4 缩略语` 自动归并），每个子块通过 `parent_chunk_index` 绑定父块。**检索时只用精细 `child` 子块建索引与打分（保证找得准），生成回答时自动回取所属 `parent` 父块及相邻子块窗口（保证上下文完整）**。

#### （2）LangGraph 7 节点自纠错问答与核验链路

```mermaid
flowchart TD
    Q["1. 追问改写与约束保护"] --> R["2. 三路意图路由 (混合 / 拆分 / 图谱)"]
    R --> S["3. 权限过滤 + 多路召回精排"]
    S --> G["4. 证据覆盖度评估"]
    G -->|首轮召回不足| E["5. 中英双语扩检"]
    E --> S
    G -->|证据就绪| A["6. 受控生成 (查表直出 / 流式综述)"]
    A --> V["7. 确定性引用与数值核验"]
```

| 环节 | 核心工程设计 |
| --- | --- |
| **约束保护改写** | 结合历史对话改写指代性追问，同时通过守卫逻辑强制保留原问题中的书名号、表号、条款号与范围限定，避免改写丢条件 |
| **多路混合召回** | 统一权限范围过滤后，融合**版本化进程内 BM25 分片**、专用**表格行列轴索引（`TableIndex`）**与可选 **`pgvector` HNSW 语义向量**，经加权 **RRF** 融合后走可选 `/rerank` 或内置多信号学术精排器；多文献查询时按目标文献分别保留高分表格与正文候选 |
| **槽位评估与双语扩检** | 生成冻结证据包 `EvidenceBundle` 并判定 `sufficient / partial / insufficient`；首轮得分低或漏槽时自动生成中英双语学术查询词回环补检 |
| **零幻觉查表直出** | 针对无需推理的明确查表请求（且证据无待核标记），绕过模型自由转抄，直接从冻结证据输出「文献 / PDF 页码 / 表号 / 行名 / 列名 / 原文 / 引用」源表对照；同步与 SSE 流式会话共用同一套冻结证据 |
| **确定性服务端核验** | 零额外模型成本，在后端对照冻结证据逐条核查 `[n]` 引用边界、数值与归一化单位（`m/km/m²/%` 等）、比较符与否定极性（`≥/≤/不得低于/不超过/禁止`）及原表行归属，输出结构化状态与告警 |

> 完整模块源码映射与细节见 [学术 RAG 全链路设计文档](docs/rag-pipeline.md)。

---

### 4. 知识图谱、CiteSpace 风格共现网络与主题弦图

围绕文献库提供三种交互式科研计量分析视图，并结合传统算法、语义向量与大语言模型做了系统化工程优化：

- **语料自适应知识图谱与二次 AI 精炼**：
  - **动态实体类别归纳（零固定写死分类）**：构建图谱前，AI 先抽样通读当前上传文献的标题与核心段落，**完全依据语料真实学科与主题自动归纳 5–8 个核心实体类别**（跨规划、低空、医学、金融等任意学科均可无缝适配），自动过滤参考文献/致谢/附录章节；前端动态生成类别筛选标签并自动分配防冲突高对比色板。
  - **宏窗口打包 + 均匀采样提速**：将相邻正文切片打包为约 3,800 字的宏窗口，每篇文献均匀采样最多 **4 个窗口**（覆盖摘要、方法、结果、结论），把原本每篇十余次模型调用压缩到 ≤4 次，并配合并发信号量与限流指数退避重试。
  - **推理模型适配与二次 AI 精炼**：自动关闭 Qwen3 等推理模型冗余思考链并内置 `<think>` 剥离与**截断 JSON 抢救解析器**；引入独立 AI 图谱精炼引擎（`graph_ai.py`），通过跨语种向量聚类 + 批量 LLM 裁决自动完成**泛词/论文标题去噪、中英文同义别名合并、平行关系归并以及碎片类别自动收敛**。
  - **溯源与权限绑定**：每个节点和关系绑定来源文献与切片 ID，展示与图谱问答仅保留当前用户有权访问且来源完整的记录。
- **关键词共现网络与 CiteSpace 指标优化**：
  - **轻量读取与缓存提速**：只读取文本元数据列，**绝不加载 1024 维向量大字段**，显著降低内存与数据库 I/O；共现网络与主题弦图共享 10 分钟语料提取 TTL 缓存。
  - **多维学术降噪、AI 词表精炼与双语桥接**：采用 C-value 短语提取 + 学术噪声正则（屏蔽国标/地标/团标号、公文字号、图表条款与水印）+ 可选 AI 领域同义词归并；自动建立中英文等价术语桥接边（如 `垂直起降场 ↔ Vertiport`）；Louvain 聚类后执行**宏观社区收敛**防止单点碎片化，输出模块度 $Q$、4 级核心-边缘 PageRank 分层，以及 **CiteSpace 风格 Dunning LLR 聚类命名与加权轮廓系数 $S$**。
- **三模式主题弦图与 AI 图谱脉络洞察**：
  - **三模式主题划分**：支持 **跨语种语义向量聚类**（基于 Embedding KMeans++，自动将同主题中英文文献聚为一类）、**Collapsed Gibbs LDA 主题模型**（含文档长度归一化防长文淹没短文）与 **Louvain 共现社区** 三种模式一键切换，支持按课题筛选、手动排除指定文献、可选大模型润色主题名，以及点击连线直接回溯原文证据。
  - **AI 图谱脉络与研究空白洞察**：在知识图谱、共现网络与主题弦图三大视图统一集成 **AI 科研洞察面板**——先由图算法客观计算真实社区分布、高介数中心性桥接枢纽与稀疏结构洞，再交由大模型输出结构化的研究焦点、跨领域桥接概念与潜在研究空白（未配置模型时自动降级为确定性拓扑解读）。
  - **出版级排版控制与作用域指纹快照**：提供统一的分层字体排版控制台（分别精细调节聚类标题、核心枢纽、普通节点与边标签的字号、字重与显隐）；所有分析快照均按「用户权限 + 课题 + 排除列表 + 语料指纹」隔离缓存，语料变动时自动失效重算。

---

## 系统整体架构

```mermaid
flowchart TD
    UI["前端工作台 (React 19 + TypeScript + Leaflet)"]
    API["FastAPI 后端服务 (GIS / 文档解析 / RAG / 图谱计量)"]
    DB[("PostgreSQL 16\nPostGIS + pgvector")]
    S3[("MinIO\n对象存储")]
    AI["可选模型服务\n(DeepSeek / 硅基流动 / 阿里云百炼 / Ollama 等)"]

    UI -->|REST / SSE| API
    API --> DB
    API --> S3
    API -.->|纯 httpx| AI
```

| 架构层次 | 核心技术 | 主要职责 |
| --- | --- | --- |
| **前端工作台（`frontend/`）** | React 19, TypeScript, Vite 7, Leaflet, Turf.js, Proj4, Chroma.js, KaTeX, Zustand, localforage | 地图画布、坐标纠偏、样式引擎、本地 IndexedDB 模式、文献三标签阅读器、流式问答、图谱/共现/弦图可视化、审核与平台后台 |
| **后端服务（`backend/`）** | Python 3.12+, FastAPI, SQLAlchemy Async, GeoPandas, Rasterio, PyMuPDF, RapidOCR, LangGraph, NetworkX | 空间数据入库/投影/COG/导出、多角色鉴权与审核、持久队列文档解析、父子切片混合 RAG 与核验、图谱与文献计量计算 |
| **数据与存储（`infra/`）** | PostgreSQL 16（PostGIS + pgvector + pg_trgm）、MinIO | 业务与权限表、GiST 空间索引与行政区划底表、父子切片与向量索引、原始文件/COG 预览/Markdown/插图存储 |
| **模型接入层（可选）** | 纯 `httpx` 异步连接池 | 按需对接标准 `/chat/completions`、`/embeddings`、`/rerank` HTTP 接口的云端或本地模型 |

> 详细数据库表结构、对象路径、权限规则与 API 清单见 [系统架构与数据流](docs/architecture.md)。

---

## 模型接入与渐进降级策略

后端通过纯 `httpx` 异步客户端直接调用标准 REST HTTP 接口（`/chat/completions`、`/embeddings`、`/rerank`），自由适配 **DeepSeek、硅基流动（SiliconFlow）、阿里云百炼（DashScope）、本地 Ollama / vLLM / BGE-Reranker** 等模型服务，并支持按配置逐级增强与优雅降级：

| 配置档位 | 需填写的配置 | 实际可用能力 |
| --- | --- | --- |
| **零 API 档（免费离线）** | 全部留空 | 全部 GIS 空间共享/制图/导出/行政区识别 + 本地免费 RapidOCR 扫描件解析 + PDF/Word 表格解析 + BM25 词法与表格检索 + 关键词共现分析；文献问答自动降级为「原文章节与页码精准摘录」 |
| **轻量推荐档** | 仅填 `LLM_*`（如 DeepSeek 或本地 Ollama） | 开启完整 LangGraph 自纠错 RAG 问答、多轮追问改写、零幻觉查表直出、确定性引用/数值核验与知识图谱构建 |
| **高精度混合检索档** | `LLM_*` + `EMBEDDING_*` + `RERANK_*` | 叠加 `pgvector` HNSW 语义检索 + RRF 双路融合 + 跨编码器精排，显著提升中英文跨语种与语义召回效果 |
| **多模态增强档（可选）** | 按需追加 `FORMULA_VLM_*` / `OCR_VLM_*` / `DOC_PARSER_*` | 密集公式页按需转 LaTeX、云端视觉 OCR（失败自动回退本地 RapidOCR）或接入外部 MinerU / Docling 解析网关 |

---

## 快速开始（Docker Compose）

### 环境要求
- Docker 24+ 与 Docker Compose v2+
- 建议可用内存 ≥ 4 GB

### 1. 克隆仓库并准备环境变量

```bash
git clone https://github.com/dayu-520/resilience-atlas.git
cd resilience-atlas
cp .env.example .env
```

打开 `.env` 文件，修改默认数据库密码与 `JWT_SECRET`；如需启用文献问答与知识图谱，按需填入你的模型服务地址与密钥（若仅使用 GIS 共享可视化与本地检索可先留空）。

### 2. 一键启动服务

```bash
docker compose up --build -d
```

### 3. （可选）导入中国行政区划底表

导入后即可在地图上**双击任意区域**识别行政区并发现覆盖数据：

```bash
docker compose exec api python3 scripts/seed_admin_regions.py
```

### 4. 访问入口

| 服务 | 默认地址 |
| --- | --- |
| **平台 Web 工作台** | http://localhost:8080 |
| **FastAPI 接口文档（Swagger）** | http://localhost:8000/docs |
| **健康检查接口** | http://localhost:8080/api/health |
| **MinIO 对象存储控制台** | http://localhost:9001 |

---

## 环境变量速查

完整配置模板与注释见 [`.env.example`](.env.example)：

| 变量组 | 关键配置项 | 说明 |
| --- | --- | --- |
| **基础与安全** | `POSTGRES_*`, `MINIO_ROOT_*`, `JWT_SECRET`, `PLATFORM_ADMIN_USERNAME` | PostgreSQL、MinIO 凭据、JWT 签名密钥与平台管理员用户名 |
| **对话大模型** | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | 标准 `/chat/completions` 接口（适配 DeepSeek、硅基流动、阿里云百炼、Ollama、vLLM 等） |
| **向量模型（可选）** | `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | 标准 `/embeddings` 接口（默认 1024 维）；留空走内置 BM25 词法与表格索引 |
| **精排模型（可选）** | `RERANK_BASE_URL`, `RERANK_API_KEY`, `RERANK_MODEL` | 标准 `/rerank` 接口；留空走内置多信号学术精排器 |
| **公式与 OCR（可选）** | `FORMULA_VLM_*`, `OCR_ENGINE_MODE`, `OCR_VLM_*`, `INGEST_WORKERS` | OCR 默认 `local`（本地 CPU RapidOCR 零费用）；公式 VLM 仅对密集公式页按需触发 |
| **外部解析（可选）** | `DOC_PARSER_PROVIDER`, `DOC_PARSER_BASE_URL`, `DOC_PARSER_API_KEY` | 可选 `builtin`（默认）\| `mineru` \| `docling` |

---

## 项目结构

```text
.
├── frontend/                     # React 19 + TypeScript + Vite 7 + Leaflet 工作台
│   ├── src/components/           # 地图画布、图层/数据/制图/团队/审核/设置/平台后台、文献工作室、图谱/共现/弦图
│   ├── src/lib/                  # API 客户端、IndexedDB 本地仓库、WGS-84/GCJ-02 纠偏、色带与样式引擎、表格解析
│   └── src/styles/               # 陶瓷浅白 / 曜石钛黑双主题样式体系
├── backend/                      # FastAPI 异步后端（Python 3.12+）
│   ├── app/
│   │   ├── routers/              # auth / workspaces / projects / datasets / literature / review / admin
│   │   ├── rag/                  # LangGraph 编排、改写守卫、BM25/TableIndex、RRF 融合、权限范围、查表直出与确定性核验
│   │   ├── services/             # 空间导出、坐标转换、PDF/Word 表格、插图/公式/RapidOCR、持久队列、图谱/CiteSpace/弦图
│   │   ├── ingestion.py          # 空间矢量/栅格入库、投影规范化与 COG 预览构建
│   │   └── llm.py                # 纯 httpx 异步模型客户端与流式/工具调用容错层
│   ├── scripts/                  # 行政区导入、栅格预览重建、离线评测与基准脚本
│   └── tests/                    # 覆盖 GIS、安全、权限、表格解析、RAG 与图谱计量的测试套件
├── infra/                        # PostGIS + pgvector 定制 Postgres Dockerfile 与初始化 SQL
├── examples/                     # 示例 GeoJSON 空间数据与合成文献离线回归样例
├── docs/
│   ├── architecture.md           # 系统架构、数据模型、权限体系与 API 清单
│   └── rag-pipeline.md           # 学术 RAG 全链路、父子切片与核验工程设计详解
├── .env.example                  # 环境变量安全模板
├── docker-compose.yml            # Docker Compose 一键编排
└── LICENSE                       # MIT 开源协议
```

---

## 本地开发与验证

```bash
# 前端测试、代码检查与生产构建
cd frontend
pnpm install
pnpm test
pnpm run lint
pnpm run build

# 后端语法检查与单元测试
cd ../backend
python -m compileall -q app scripts tests
pytest -q
```

---

## 安全与开源协议

- **隐私与密钥防护**：`.env`、`.env.*`（`.env.example` 除外）、私钥（`*.key` / `*.pem`）、数据库备份（`*.dump`）和运行期数据目录（`backend/data/`）均已纳入 `.gitignore`，请勿提交真实密钥或私密业务文件。
- **生产部署提醒**：对外开放访问前，请务必修改默认数据库密码与 `JWT_SECRET`，并按实际域名收紧 `CORS_ORIGINS`。
- **开源协议**：本项目基于 [MIT License](LICENSE) 开源。
