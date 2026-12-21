# 韧性云图 2.0 · Resilience Atlas

> 面向城市规划、空间地理与科研团队的一体化 **GIS 空间数据共享可视化 + 科研文献可溯源 RAG 知识库 + 文献计量与知识图谱** 协作平台。

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript-61DAFB?logo=react)](https://react.dev/)
[![PostGIS + pgvector](https://img.shields.io/badge/Database-PostgreSQL%2016%20%7C%20PostGIS%20%7C%20pgvector-336791?logo=postgresql)](https://postgis.net/)
[![Docker Compose](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED?logo=docker)](https://docs.docker.com/compose/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 核心特性

### 1. 空间数据资产共享与制图工作台
- **多格式入库与导出**：支持 Shapefile ZIP、GeoJSON、GeoTIFF 单个或批量上传；自动投影识别与 EPSG 补全、字段统计、COG 栅格预览；支持导出为 GeoJSON / GeoPackage / Shapefile ZIP / CSV / GeoTIFF（默认 WGS-84，可选 GCJ-02）。
- **专业地图渲染与交互**：集成高德路网、ArcGIS 卫星、CARTO 深浅色底图；支持矢量单色 / 唯一值 / 分级渲染、栅格连续 / 分段渲染、色带切换、动态图例与 PostGIS 行政区空间识别；同时保留基于 IndexedDB 的纯浏览器本地模式。
- **课题与资产元信息管理**：按研究课题归类空间数据与文献，支持标签、字段摘要与共享图层样式配置。

### 2. 学术文献库、高精度表格/公式解析与可溯源 RAG
- **多格式文档解析**：支持 PDF、Word（`.docx`）、Markdown、TXT 上传与去重，内置在线 Markdown 阅读器与原件下载；针对学术论文与技术标准优化了 PDF 表格提取、图表摘录、数学公式 LaTeX 渲染及扫描件离线 RapidOCR。
- **混合检索与严格溯源问答**：
  - **开箱即用**：仅配置 OpenAI 兼容的 **LLM API Key**，即可启用中英文词法扩展 + BM25 检索 + 父子层级上下文窗口；
  - **双路增强**：按需配置 Embedding / Rerank API（如 `BAAI/bge-m3`、`BAAI/bge-reranker-v2-m3`）后，自动升级为 **pgvector 语义 + 关键词 RRF 混合检索与精排**；
  - **流式会话与证据核验**：支持多轮追问改写、指定文献范围限定、引用卡片与原文定位，以及后端数值 / 表格行证据核验。
- **知识图谱与文献计量分析**：自动构建工作区级实体-关系知识图谱，支持关键词共现网络、CiteSpace 风格社区聚类与主题弦图可视化。

### 3. 多角色科研协作与权限治理
- **工作室管理员（`owner`）**：管理成员加入审批、数据与文献审核队列、切片维护及全库治理。
- **研究员（`editor`）**：上传并共享空间数据与文献，配置共享图层样式，管理个人资产。
- **只读查看者（`viewer`）**：浏览共享地图、检索与问答文献、查看图谱并下载已过审资产。
- **平台管理员**：通过 `PLATFORM_ADMIN_USERNAME` 指定，管理全局用户、工作室与对象存储配额。

---

## 技术栈

| 模块 | 技术选型 |
| --- | --- |
| **前端工作台** | React 19, TypeScript, Vite, Leaflet, Zustand, KaTeX, Vitest |
| **后端服务** | Python 3.12+, FastAPI, SQLAlchemy Async, LangGraph, PyMuPDF, RapidOCR, GeoPandas, Rasterio, NetworkX |
| **数据与存储** | PostgreSQL 16 (PostGIS + pgvector + pg_trgm), MinIO (S3 兼容对象存储) |
| **容器部署** | Docker Compose, Nginx |

更多系统组件拓扑、权限模型与接口说明见 [系统架构与数据流](docs/architecture.md)。

---

## 快速开始（Docker Compose）

### 1. 克隆仓库并准备环境变量

```bash
git clone https://github.com/dayu-520/resilience-atlas.git
cd resilience-atlas
cp .env.example .env
```

编辑 `.env` 文件，修改默认数据库密码与 `JWT_SECRET`，并填入你的 OpenAI 兼容大模型 API Key（支持 DeepSeek、硅基流动、阿里云百炼、OpenAI 或本地 Ollama 等）。

> **安全提示**：`.env` 已被 `.gitignore` 忽略，请勿将真实 API Key、数据库密码或私有证书提交到版本库。

### 2. 启动全栈服务

```bash
docker compose up --build -d
```

（可选）初始化中国行政区划空间底表，以启用地图双击空间识别：

```bash
docker compose exec api python3 scripts/seed_admin_regions.py
```

### 3. 访问服务

| 服务 | 默认地址 |
| --- | --- |
| 平台 Web 工作台 | http://localhost:8080 |
| FastAPI 接口文档（Swagger） | http://localhost:8000/docs |
| MinIO 对象存储控制台 | http://localhost:9001 |

---

## 环境变量说明

完整模板请参考 [.env.example](.env.example)，核心配置项如下：

| 变量名 | 必填 | 说明 |
| --- | --- | --- |
| `POSTGRES_PASSWORD` / `MINIO_ROOT_PASSWORD` | 建议修改 | 数据库与 MinIO 密码，生产环境务必替换为高强度随机串 |
| `JWT_SECRET` | 建议修改 | 登录鉴权签名密钥，生产环境务必替换为长随机字符串 |
| `PLATFORM_ADMIN_USERNAME` | 可选 | 指定平台级管理员用户名 |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | 问答必填 | OpenAI 兼容对话模型配置（默认适配 DeepSeek） |
| `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` | 可选 | 向量模型配置；留空时自动降级为内置词法检索 |
| `RERANK_BASE_URL` / `RERANK_API_KEY` | 可选 | 精排模型配置；留空时使用内置多信号学术精排器 |
| `FORMULA_VLM_BASE_URL` / `FORMULA_VLM_API_KEY` | 可选 | 密集数学公式页按需转 LaTeX 的视觉模型配置 |
| `OCR_ENGINE_MODE` | 可选 | 扫描件 OCR 模式，默认 `local`（纯本地 RapidOCR，零 API 费用） |

---

## 项目结构

```text
.
├── frontend/               # React 19 + TypeScript + Vite + Leaflet 工作台
├── backend/                # FastAPI 后端、GIS 处理、RAG 检索核验与知识图谱服务
│   ├── app/
│   │   ├── rag/            # 切片、索引、混合检索、LangGraph 编排、表格问答与核验
│   │   ├── routers/        # auth / workspaces / projects / datasets / literature / review / admin
│   │   └── services/       # GIS 导出、PDF 表格/图表/公式/OCR 解析、知识图谱与文献计量
│   ├── scripts/            # 行政区初始化、检索基准与离线评测脚本
│   └── tests/              # 后端单元测试与回归测试
├── infra/                  # PostGIS + pgvector 定制 Postgres Dockerfile 与初始化 SQL
├── examples/               # 示例空间数据与合成文献离线测试样例
├── docs/                   # 系统架构文档
├── .env.example            # 环境变量安全模板
└── docker-compose.yml      # 一键编排配置
```

---

## 本地开发与测试

### 前端

```bash
cd frontend
pnpm install
pnpm test
pnpm run lint
pnpm run build
```

### 后端

```bash
cd backend
python -m compileall -q app scripts tests
pytest -q
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
