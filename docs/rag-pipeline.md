# 学术文献 RAG 全链路工程设计

本文档详细介绍 **韧性云图 2.0** 文献 RAG 子系统的完整技术链路，所有设计均直接对应 `backend/app/rag/` 与 `backend/app/services/` 中的实际实现。

---

## 1. 设计目标

规划标准、政策文件与学术论文具有**长跨度、多表格、含公式插图、中英双语混排、数值与限定条件高度敏感**的特点。本系统的 RAG 链路围绕四条工程原则构建：

1. **结构保真优先于纯文本提取**：表格行列层级、合并单元格、比较符（`≥`/`≤`）、单位、表注与插图说明必须在入库阶段结构化保留，而不是压扁成无结构文本。
2. **证据冻结与可控召回**：先确定用户权限和文献范围，再从词法、表格行列轴与可选向量多路召回并冻结证据包（`EvidenceBundle`），问答与核验严格绑定同一份冻结证据。
3. **查表零转抄 + 生成后确定性核验**：明确的表格查值请求绕过模型自由生成，直接输出源表单元格对照；需要综合分析的回答在后端通过零模型成本的确定性核验器逐项检查引用、数值、单位与比较关系。
4. **零厂商锁定与渐进降级**：无外部 Embedding / Rerank / VLM 甚至无对话模型 Key 时，系统仍保持完整可用，按配置逐级增强能力。

---

## 2. 阶段一：文档入库、解析与层次化切片

核心模块：`rag/ingestion.py`、`services/ingest_queue.py`、`services/markdown_converter.py`、`services/text_cleaner.py`、`services/pdf_tables.py`、`services/table_schema.py`、`services/markdown_tables.py`、`services/figure_extractor.py`、`services/formula_parser.py`、`services/ocr_engine.py`、`services/external_parser.py`。

### 2.1 去重与持久化异步队列
- **内容去重**：上传时计算字节级 `SHA-256`（`compute_content_sha256`），同工作区命中相同文件时直接去重并返回已有文献与分组信息，避免重复解析与索引膨胀。
- **持久任务队列**：任务状态持久化在 PostgreSQL 中，后台 Worker 通过行锁并发消费（并发数由 `INGEST_WORKERS` 控制）；进程意外中断时数据库自动释放锁，重启后自动恢复未完成入库任务。

### 2.2 多模态学术解析
1. **8 维度文本清洗**（`services/text_cleaner.py`）：执行原始 Unicode 净化、行内排版修复、英文断词连字符合并、页眉页脚与参考文献末尾噪声过滤、中英双语检测与规范化。
2. **PDF 三级表格恢复与统一表结构**（`services/pdf_tables.py` + `services/table_schema.py`）：
   - 按优先级依次执行 **有框表**（PyMuPDF 线框网格）→ **学术三线表**（顶线/表头底线/底线横线布局）→ **无框对齐表**（带显式表题锚定），并对重叠区域自动去重；
   - 还原跨行/跨列合并单元格与多级表头路径，过滤目录点线与正文“见表 X”误判；
   - **透明位图比较符还原**：针对国内规范 PDF 常见的独立透明位图符号，通过墨迹边界模板匹配精准恢复 `≥` 与 `≤`；
   - **跨页续表关联与待核标记**：当表号、列签名与相邻页续表信号一致时关联续表；遇到乱码/无法确认表头/无框推定时显式附加质量标记（如 `unreadable_glyph`、`unknown_header`），防止下游静默误答。
3. **Word 与原生 Markdown 表格规范化**（`services/markdown_tables.py`）：兼容 `.docx` 合并单元格、空列清理、管道符转义与 GFM 规范化。
4. **插图提取与正文解释关联**（`services/figure_extractor.py`）：识别中英文图题（`图 1` / `Fig. 1`），高 DPI 裁切包含光栅与矢量图形的完整区域存入 MinIO，并自动检索正文对该插图的解释段落生成专属 `[插图索引]` 切片。
5. **数学公式按需增强**（`services/formula_parser.py`）：本地内置 MathType / Windows Symbol 私有区字符映射（`U+F020..U+F0FF` → 标准 Unicode 希腊字母与运算符）；当且仅当配置了 `FORMULA_VLM_API_KEY` 且检测到页面含密集公式时，按页渲染转写为 `$...$` / `$$...$$` 标准 LaTeX，前端由 KaTeX 渲染。
6. **双引擎扫描件 OCR**（`services/ocr_engine.py`）：逐页检测扫描页/图像页，默认使用 **100% 本地免费离线 RapidOCR（PP-OCRv4 ONNX，纯 CPU）**；也可配置 `OCR_ENGINE_MODE=auto` 优先调用云端视觉大模型并在限流或单页失败时自动回退本地，全程向前端推送逐页 OCR 进度。
7. **外部解析网关**（`services/external_parser.py`）：支持通过 `DOC_PARSER_PROVIDER=mineru | docling` 无缝接入外部高精度解析服务。

### 2.3 五模板父子层级切片与原子块保护
核心实现位于 `services/markdown_converter.py` 的 `chunk_standard_markdown()`：

- **统一双语语义单位预算**：按 `1 个汉字 = 1 语义单位、1 个英文词 = 1 语义单位` 计算（默认 `chunk_size=720` 映射为 `target_units ≈ 350`、软上限 ~490、最小块 85、滑窗重叠 ~65），避免中英文文档因字节长度差异导致切块过碎或过长。
- **五类文档自适应模板**（`paper` / `policy` / `standard` / `report` / `general`）：
  - `paper` / `standard` 自动识别并剔除末尾 `参考文献 / References / 致谢`；
  - `policy` / `standard` 关闭普通滑窗重叠，改为按条款（`第 X 条` / 条文编号）完整切分，超长条款通过 `_split_long_article_with_stem_units` 带条文主干拆分。
- **三类原子块保护**：
  - **表格（`kind="table"`）**：绑定前文表题，严格按行边界切分；超长表分片时在**每个子块自动复写表题、表头与短表注**，保留 `table_id` 与行范围 `table_row_range`；
  - **公式（`kind="formula"`）**：`$$...$$` 展示公式作为原子块保护，不被跨页拼接或断句拆裂；
  - **插图（`kind="figure"`）**：单独构建包含裁切图、图题与正文解释段的插图子块，并精准插回对应小节与页码之后。
- **一章一唯一父块与双向扩展**：
  - 正文前置的导读/摘要/前言归并为唯一 `文档导读` 父块，正文严格保持 **1 章 = 1 唯一父块**（零重复父标题），并自动合并连续的微型短条款/附录（如 `1 范围 — 4 缩略语`）；
  - 每个子块通过 `parent_chunk_index` 指向所属父块：**检索时仅对精细 `child` 子块打分以保证定位准确，生成回答时自动回取所属 `parent` 父块及相邻子块窗口以补全上下文**。

---

## 3. 阶段二：范围控制与多路混合检索

核心模块：`rag/scope.py`、`rag/query_plan.py`、`rag/lexical.py`、`rag/lexical_index.py`、`rag/fusion.py`。

1. **统一权限与范围解析**（`rag/scope.py`）：综合工作室、用户角色、课题过滤、前端指定文献 ID 与审核状态构建严格过滤条件；多轮追问检测到范围变化时自动隔离历史上下文。
2. **结构化查询规划**（`rag/query_plan.py`）：提取精确引用锚点（书名号 `《...》`、表号 `表4.1` / `表4.1-1` / `Table A.1`、条款号、国标/地标编号），判断表格意图、数值计量意图与多文献对比意图。
3. **版本化进程内 BM25 分片与表格行列索引**（`rag/lexical_index.py`）：
   - 按可见语料版本构建进程内缓存分片（`LexicalShard` + `ShardCache`），中英文双语分词计算 BM25；
   - 专门构建 **`TableIndex`** 对表格表号、行轴名称与列轴名称建立结构化匹配，提升按指标名、行名或列名精准命中目标表的召回率；
   - 多文献查询时按目标文献分别保留高分表格与正文候选，避免单一长文献挤占全部 Top-K 名额。
4. **可选语义向量通道**（`rag/fusion.py`）：配置 `EMBEDDING_API_KEY` 后，并发调用 `pgvector` HNSW 余弦相似度检索，与词法通道通过**加权 RRF（Reciprocal Rank Fusion）** 合并排序。
5. **两级精排**：配置 `RERANK_API_KEY` 时调用标准 `/rerank` HTTP 接口精排；未配置时自动启用内置多信号学术精排器（综合精确表号/条款命中、短语覆盖、多文献均衡与插图/表格意图加权）。

---

## 4. 阶段三：LangGraph 7 节点自纠错问答编排

核心模块：`rag/graph.py`、`rag/evidence.py`、`rag/table_answer.py`、`rag/verify_answer.py`。

`build_rag_graph()` 编译了一个由 7 个节点组成的有向状态图：

| 节点 | 核心职责 |
| --- | --- |
| **`rewrite`** | 结合多轮对话历史将指代性追问改写为独立完整检索问句，并通过 `guard_rewrite_constraints` 守卫强制保留原问题中的书名、表号、条款号与限定词。 |
| **`route`** | 根据问题特征分为三路：`hybrid`（常规混合检索）、`decompose`（多文献对比/综述类拆分为多条子查询并行检索并 RRF 合并）、`kg`（机制/关系/影响类问题叠加工作区知识图谱子图上下文）。 |
| **`retrieve`** | 执行权限受控的多路混合检索与父上下文窗口扩展，汇总候选切片与检索模式（`hybrid` / `lexical`）。 |
| **`grade`** | 调用 `select_evidence` 进行槽位感知的证据选择与表格单元格对齐，产出不可变的冻结证据包 `EvidenceBundle`（含 `coverage_status` 与 `missing_slots`）。 |
| **`expand`** | 条件触发：若首轮最高分低于阈值或证据槽位缺失，调用 `expand_academic_queries` 生成中英文学术扩展查询词，回环进入 `retrieve` 补检。 |
| **`generate`** | 三条受控路径：<br>1. **直接查表直出通道**（`table_lookup_answer`）：针对无需推理的明确查表需求且无待核标记时，直接从冻结证据渲染标准 Markdown 源表对照（含文献名、PDF 页码、表号、原表行名、原表列名、单元格原文、引用编号）；<br>2. **模型受控综合生成**：将冻结证据与相邻父窗口注入提示词，生成带 `[n]` 标注的回答（支持同步与 SSE 流式共用同一套证据准备 `prepare_literature_qa`）；<br>3. **无模型降级**（`extracts_only`）：未配置 `LLM_API_KEY` 时直接返回带章节与页码的精准摘录。 |
| **`citation_check`** | 执行零模型开销的确定性核验（`verify_answer_against_evidence`），不依赖二次 LLM 自评，直接对照冻结证据逐条核查事实一致性。 |

---

## 5. 阶段四：确定性证据与引用核验规则

`rag/verify_answer.py` 在后端对生成结果执行规则化校验，输出 `answer_status`（`answer` / `partial` / `insufficient` / `extracts_only`）、逐句 `claims`、`missing_slots` 与 `citation_issues`：

- **引用索引合法性**：检查回答中所有 `[n]` 编号是否落在本次冻结证据范围内，识别无依据的越界引用或空引用。
- **数值与单位一致性**：抽取数值与单位并执行归一化映射（如 `米→m`、`千米/公里→km`、`平方米→m2`、`平方公里/平方千米→km2`、`小时→h`、`摄氏度→°C` 等），拦截数值篡改、数字子串误匹配与单位偷换。
- **比较符与否定极性校验**：对比原文与回答中的上下限与否定语义（`≥ / 不得低于 / 至少` vs `≤ / 不超过 / 至多` vs `禁止 / 不得 / 并非`），防止阈值方向反转。
- **表格单元格与行归属校验**：当回答引用表格数据时，校验表号、行名、列名与单元格原值是否真实存在于同一条冻结证据中，防止跨行/跨文献数值张冠李戴；若证据包含 `表格待核` / `符号待核` 标记，则限制作为确定性结论输出并提示复核原页。

---

## 6. 离线评测与基准工具

项目在 `backend/app/rag/evaluation.py` 与 `backend/scripts/` 中内置了面向工程回归的评测工具链：

- **三层评测指标**（`rag/evaluation.py`）：支持检索层（Recall@K / MRR / Span 命中）、表格逐单元格精度（`missing_table_cells`）、BadCase 自动归因以及多轮运行基线对比（`compare_eval_runs`）。
- **合成样例回归**（`backend/scripts/check_research_examples.py` + `examples/evaluation/`）：仓库自带无业务敏感信息的合成文献与测试集，可在零外部密钥环境下验证检索与多轮改写回归。
- **检索性能基准**（`backend/scripts/benchmark_lexical_index.py`、`benchmark_rag_postgres.py`）：用于评估不同切片规模下的 BM25 分片与 PostgreSQL 检索延迟。
