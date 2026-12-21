from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import re
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import networkx as nx
import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from ..models import DocumentChunk, KGEntity
from ..schemas import (
    CooccurrenceEdgeOut,
    CooccurrenceMetaOut,
    CooccurrenceNetworkOut,
    CooccurrenceNodeOut,
    KGCommunityOut,
    LLRTermOut,
)
from .analysis_snapshots import document_analysis_signature, load_analysis_documents
from .citespace_metrics import (
    compute_weighted_silhouette,
    infer_document_year,
    rank_cluster_llr_terms,
)

# Shared in-memory corpus term extraction TTL cache (10 min) across co-occurrence & topic-chord
_COOC_TERM_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_COOC_TERM_CACHE_TTL_SEC = 600.0


async def load_lightweight_parent_chunks(
    db: AsyncSession,
    doc_ids: list[uuid.UUID],
) -> list[tuple[str, str, int | None, str | None, str]]:
    """Fetch only text metadata columns (never 1024-dim pgvector embeddings!), preferring parent chunks.

    Returns tuples of (chunk_id, doc_id, page_number, section_title, content).
    """
    if not doc_ids:
        return []
    parent_rows = (
        await db.execute(
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.page_number,
                DocumentChunk.section_title,
                DocumentChunk.content,
            )
            .where(
                DocumentChunk.document_id.in_(doc_ids),
                DocumentChunk.chunk_level == "parent",
            )
            .order_by(DocumentChunk.document_id.asc(), DocumentChunk.chunk_index.asc())
        )
    ).all()

    docs_with_parents = {row[1] for row in parent_rows}
    missing_doc_ids = [did for did in doc_ids if did not in docs_with_parents]
    fallback_rows = []
    if missing_doc_ids:
        fallback_rows = (
            await db.execute(
                select(
                    DocumentChunk.id,
                    DocumentChunk.document_id,
                    DocumentChunk.page_number,
                    DocumentChunk.section_title,
                    DocumentChunk.content,
                )
                .where(DocumentChunk.document_id.in_(missing_doc_ids))
                .order_by(DocumentChunk.document_id.asc(), DocumentChunk.chunk_index.asc())
            )
        ).all()

    results: list[tuple[str, str, int | None, str | None, str]] = []
    for cid, did, page_number, section_title, content in (*parent_rows, *fallback_rows):
        text = (content or "").strip()
        if len(text) < 40:
            continue
        title = (section_title or "").strip()
        if title and _ZH_INVALID_SECTION_RE.match(title):
            continue
        results.append((str(cid), str(did), page_number, title or None, text))
    return results

# ---------------------------------------------------------------------------
# 1. Rigorous Academic Noise / Standard / Place-Name / Agency Filters
# ---------------------------------------------------------------------------

# National / industry / local / group / enterprise / aviation technical standard codes
# Covers GB/T 50001, DB 43/T 2511—2022, T/SDTRB XXXX-2026, T/CCAATB 0062—2024, MH/T XXXX-2026, CCAR-117-R2, ISO 9001...
_STANDARD_CODE_RE = re.compile(
    r"^(?:"
    r"[TQ]/[A-Za-z][A-Za-z0-9\-]{1,16}\s*[-—–]?\s*(?:\d+|X{2,})|"
    r"DB\s*\d{2,4}(?:/[TZ])?\s*[-—–]?\s*(?:\d+|X{2,})|"
    r"(?:GB(?:/[TZ])?|GJB|JGJ(?:/T)?|CJJ(?:/T)?|JTJ|JTG(?:/T)?|MH(?:/T)?|SL(?:/T)?|HJ(?:/T)?|"
    r"TB(?:/T)?|DL(?:/T)?|SY(?:/T)?|YD(?:/T)?|NB(?:/T)?|QX(?:/T)?|XF(?:/T)?|GA(?:/T)?|CECS|"
    r"CCAR|AC|AP|ISO|IEC|ASTM|FAA|ICAO|ICS|CCS)\s*[-—–]?\s*(?:\d+|X{2,})"
    r")(?:[\.\-—–/][A-Za-z0-9]+)*$",
    re.IGNORECASE,
)

# Document internal structural/reference labels (表4.2.2, 图1.1, 附表A.1, 附录A, 第12条, Table 2.1, Fig. 3...)
_DOC_REF_CODE_RE = re.compile(
    r"^(?:"
    r"(?:附?表|插?图|图表|公式|式|附录|附则|条文|条款|章节)\s*[\(\[（]?\s*[A-Za-z0-9一二三四五六七八九十]+(?:[\.\-—–][A-Za-z0-9]+)*\s*[\)\]）]?|"
    r"(?:table|tab\.?|fig(?:ure)?\.?|eq(?:uation)?\.?|sec(?:tion)?\.?|appendix|chapter|clause|article)\s*[A-Za-z0-9]+(?:[\.\-—–][A-Za-z0-9]+)*|"
    r"第[一二三四五六七八九十百千0-9]+[章节篇部条款项节](?:\s*[\u4e00-\u9fff]{0,2})?"
    r")$",
    re.IGNORECASE,
)

# Government dispatch document numbers (国发〔2024〕1号, 鲁政办字〔2025〕12号)
_GOV_DISPATCH_NUM_RE = re.compile(r"[〔\[]\s*(?:19|20)\d{2}\s*[〕\]]\s*\d+\s*号")

# Pure numeric + measurement unit fragments (30 min, 12 h, 500 m, 85 mm/h, 15 dB...)
_NUMERIC_UNIT_RE = re.compile(
    r"^(?:[\d,\.\-—–~×x/±≤≥<>]+\s*)+(?:%|‰|°|℃|㎡|m²|km²|mm|cm|dm|km|m|kg|mg|g|t|"
    r"ms|min|mins|hr|hrs|h|s|d|yr|yrs|db|dba|hz|khz|mhz|ghz|kw|mw|kv|v|w|a|pa|kpa|mpa|kn|n|"
    r"mm/h|m/s|km/h|年|月|日|天|小时|分钟|秒|元|万元|亿元|个|项|处|座|台|架|条|次|倍)$",
    re.IGNORECASE,
)

# Book / regulation / policy document titles wrapped in 《...》 or ending with generic legal/normative document nouns
_BOOK_TITLE_RE = re.compile(r"^[《〈].+[》〉]$")
_TRAILING_VERSION_PAREN_RE = re.compile(r"[（(][^（）()]{1,18}(?:年|版|征求意见稿|试行|修订|草案)[^（）()]*[）)]$")
_DOC_TITLE_SUFFIX_RE = re.compile(
    r"(?:管理暂行条例|管理条例|管理办法|暂行办法|实施办法|实施细则|技术规范|设计规范|防火规范|建设规范|"
    r"荷载规范|通用规范|验收规范|施工规范|运行规范|工程建设规范|项目规范|安全规范|行为规范|制度规范|控制规范|选址规范|"
    r"通用要求|技术要求|管理要求|建设要求|设计通则|技术指引|设计标准|建设标准|技术标准|质量标准|"
    r"鉴定标准|统一标准|环境标准|分类标准|"
    r"选址技术指南|选址指南|布设指南|编制指南|建设指南|技术指南|工作指南|指导意见|行动计划|"
    r"总体规划|体系规划|发展规划|专项规划|布局规划|运行程序|最低标准|标准体系|人民政府规章|地方性法规|行政法规|通知|公告|规定)$"
)

# Normative/standard boilerplate clauses & truncated clause fragments
_ZH_BOILERPLATE_CLAUSE_RE = re.compile(
    r"^(?:"
    r"(?:均|并)?(?:应|宜|须)?符合(?:下列|本|国家|现行|行业|地方|有关|相关).*|"
    r"(?:下列|上述|本条|有关|相关|现行)(?:规定|要求|标准|规范|条款|条文).*|"
    r".*(?:下列规|列规定|条规定|条文说|条文说明|现行国家标|性工程建|通用规|设计规|防火规|建设规|荷载规|施工规|验收规|建筑设)$|"
    r"(?:国家|行业|地方|团体|现行)(?:有关)?(?:标准|规范)|"
    r".*相关标准$"
    r")$"
)

# Common PDF watermark / WeChat official account promo noise strings embedded in shared standards
_WATERMARK_NOISE_RE = re.compile(
    r"(?:消防经典汇编|消防大讲堂|筑龙学社|标准分享网|免费下载|微信扫码|关注公众号|版权所有|仅供学习)"
)

# Standalone Chinese provinces, municipalities, major cities, and generic government agencies
_ZH_ADMIN_PLACES: frozenset[str] = frozenset(
    {
        "北京", "北京市", "天津", "天津市", "上海", "上海市", "重庆", "重庆市",
        "河北", "河北省", "山西", "山西省", "辽宁", "辽宁省", "吉林", "吉林省", "黑龙江", "黑龙江省",
        "江苏", "江苏省", "浙江", "浙江省", "安徽", "安徽省", "福建", "福建省", "江西", "江西省",
        "山东", "山东省", "河南", "河南省", "湖北", "湖北省", "湖南", "湖南省", "广东", "广东省",
        "海南", "海南省", "四川", "四川省", "贵州", "贵州省", "云南", "云南省", "陕西", "陕西省",
        "甘肃", "甘肃省", "青海", "青海省", "台湾", "台湾省",
        "内蒙古", "内蒙古自治区", "广西", "广西壮族自治区", "西藏", "西藏自治区",
        "宁夏", "宁夏回族自治区", "新疆", "新疆维吾尔自治区", "香港", "澳门",
        "深圳", "深圳市", "广州", "广州市", "杭州", "杭州市", "南京", "南京市", "武汉", "武汉市",
        "成都", "成都市", "西安", "西安市", "苏州", "苏州市", "郑州", "郑州市", "长沙", "长沙市",
        "青岛", "青岛市", "济南", "济南市", "合肥", "合肥市", "福州", "福州市", "厦门", "厦门市",
        "宁波", "宁波市", "无锡", "无锡市", "大连", "大连市", "沈阳", "沈阳市", "哈尔滨", "哈尔滨市",
        "长春", "长春市", "石家庄", "太原", "南昌", "南宁", "昆明", "贵阳", "兰州", "海口", "珠海", "佛山", "东莞",
        "雄安", "雄安新区", "粤港澳大湾区", "长三角", "珠三角", "京津冀",
        "美国", "英国", "日本", "德国", "法国", "欧盟", "欧洲", "北美", "亚洲",
    }
)

_EN_ADMIN_PLACES: frozenset[str] = frozenset(
    {
        "china", "chinese", "beijing", "shanghai", "shenzhen", "guangzhou", "hangzhou", "nanjing",
        "wuhan", "chengdu", "chongqing", "tianjin", "suzhou", "changsha", "jinan", "qingdao",
        "hefei", "xian", "xiamen", "ningbo", "shandong", "hunan", "guangdong", "jiangsu", "zhejiang",
        "sichuan", "hubei", "henan", "hebei", "fujian", "anhui", "usa", "united states", "america",
        "europe", "uk", "japan", "germany", "france", "london", "new york", "tokyo", "singapore",
        "brazil", "brazilian", "india", "australia", "canada", "korea", "russia", "spain", "italy",
    }
)

_GOV_AGENCY_SUFFIX_RE = re.compile(
    r"(?:人民政府|市政府|省政府|县政府|区政府|国务院|公安机关|公安部门|交通运输部门|交通运输部|住房和?城乡建设部|城乡建设部|自然资源部|民航局|民用航空局|发改委|财政部|生态环境部|应急管理部|气象局|委员会|管理局|办公厅|研究院|设计院|有限公司|股份有限公司)$"
)

# Standalone year or "<Word> 2025" publication/conference metadata artifacts
_YEAR_ARTIFACT_RE = re.compile(r"^(?:[A-Za-z\u4e00-\u9fff\s\-]{0,18})?(?:19|20)\d{2}(?:年)?$")

# Comprehensive bilingual academic stopwords (function words & generic scholarly boilerplate)
_ZH_STOPWORDS: frozenset[str] = frozenset(
    {
        "的", "了", "在", "是", "和", "与", "及", "对", "为", "中", "以", "上", "下", "等", "也", "都", "将", "被", "把",
        "从", "到", "由", "于", "向", "按", "就", "而", "但", "并", "或", "且", "如", "若", "则", "因", "故", "所", "其",
        "之", "此", "该", "本", "各", "每", "可", "能", "应", "须", "要", "会", "已", "正", "不", "无", "非", "未", "更",
        "最", "很", "较", "大", "小", "多", "少", "高", "低", "新", "旧", "好", "长", "短", "强", "弱",
        "研究", "分析", "方法", "结果", "结论", "讨论", "引言", "摘要", "关键词", "参考文献", "文献", "本文", "文章",
        "论文", "学者", "作者", "指出", "认为", "发现", "表明", "显示", "说明", "提出", "探讨", "综述", "回顾",
        "基于", "通过", "采用", "利用", "结合", "根据", "按照", "针对", "围绕", "关于", "对于", "随着", "由于",
        "进行", "开展", "实现", "构建", "建立", "形成", "加强", "提升", "提高", "促进", "推动", "完善", "优化",
        "改善", "增强", "扩大", "减少", "降低", "控制", "解决", "应对", "支持", "保障", "引导", "协调", "落实",
        "包括", "涉及", "涵盖", "具有", "存在", "呈现", "体现", "反映", "决定", "影响", "作用", "效果", "意义",
        "主要", "重要", "关键", "核心", "基本", "基础", "一般", "通常", "常见", "显著", "明显", "有效", "充分",
        "不同", "相同", "相似", "相关", "密切", "广泛", "深入", "全面", "综合", "整体", "局部", "具体", "实际",
        "问题", "方面", "情况", "条件", "因素", "特征", "特点", "规律", "趋势", "变化", "过程", "阶段", "周期",
        "水平", "程度", "能力", "质量", "效率", "效益", "价值", "比例", "数量", "规模", "范围", "内容", "形式",
        "关系", "联系", "差异", "区别", "对比", "比较", "评估", "评价", "测度", "衡量", "计算", "模拟", "预测",
        "以及", "同时", "此外", "另外", "因此", "因而", "所以", "然而", "但是", "虽然", "尽管", "不仅", "而且",
        "其中", "之间", "之内", "之外", "以上", "以下", "以内", "以外", "之后", "之前", "目前", "当前", "未来",
        "近年来", "一方面", "另一方面", "总体来看", "综上所述", "可以看出", "值得注意的是", "进一步", "逐步",
        "工作", "任务", "目标", "要求", "标准", "规范", "原则", "方向", "路径", "模式", "机制", "体系", "框架",
        "系统", "模型", "数据", "指标", "参数", "变量", "样本", "区域", "地区", "地方", "我国", "全国", "世界",
        "中国", "城市", "国家", "社会", "经济", "发展", "建设", "管理", "规划", "设计", "服务", "政策", "制度",
        "表", "图", "式", "第", "章", "节", "页", "年", "月", "日", "个", "项", "种", "类", "次", "例", "组",
        "可以", "能够", "需要", "应当", "必须", "已经", "仍然", "正在", "不断", "持续", "日益", "逐渐", "加速",
        "作为", "成为", "属于", "位于", "来自", "用于", "适用于", "有利于", "有助于", "旨在", "致力于",
        "其他", "一般规定", "基本规定", "总则", "术语", "符号", "附录",
        "通用规范", "项目规范", "防火规范", "安全规章", "法律法规", "规章", "法规",
        "绿色", "安全", "功能定位", "技术要求", "通用要求", "其他起降场",
        "符合下列规定", "应符合下列规定", "下列规定", "列规定", "条规定", "本条规定",
        "有关规定", "相关规定", "其他规定", "规定执行", "下列要求", "符合要求", "符合现行",
        "现行国家标准", "国家现行标准", "现行行业标准", "现行地方标准", "国家标准",
        "行业标准", "地方标准", "团体标准", "现行标准", "条文说明", "标准化文件",
        "强制性工程建设规范", "工程建设规范", "通用航空相关标准",
        "建筑设计", "建筑内", "室外", "室内", "大于", "小于", "不宜", "不应", "严禁", "不得",
        "用房", "分隔", "布置", "施工", "自动", "数字", "场景", "障碍",
    }
)

# Automatically derived 2-char truncated administrative suffixes (e.g. 圳市/京市/海市/东省)
_ZH_ADMIN_PLACE_SUFFIXES: frozenset[str] = frozenset(
    p[-2:] for p in _ZH_ADMIN_PLACES if len(p) >= 3 and p[-1] in ("市", "省", "区", "县")
)

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have", "has", "had", "not",
        "but", "can", "will", "all", "one", "two", "three", "more", "most", "other", "some", "such", "than",
        "too", "very", "also", "into", "over", "after", "between", "through", "during", "under", "within",
        "without", "about", "above", "below", "using", "used", "use", "based", "study", "studies", "research",
        "paper", "article", "results", "result", "method", "methods", "methodology", "analysis", "approach",
        "model", "models", "data", "table", "figure", "fig", "section", "et", "al", "however", "therefore",
        "thus", "moreover", "furthermore", "although", "while", "where", "which", "when", "what", "their",
        "these", "those", "there", "here", "been", "being", "may", "might", "could", "should", "would",
        "both", "each", "many", "much", "well", "high", "low", "new", "different", "important", "significant",
        "main", "major", "level", "levels", "area", "areas", "urban", "city", "cities", "china", "chinese",
        "system", "systems", "index", "indicator", "indicators", "value", "values", "case", "cases", "show",
        "shows", "shown", "found", "indicate", "indicates", "proposed", "provide", "provides", "including",
        "include", "includes", "related", "impact", "impacts", "effect", "effects", "factor", "factors",
        "economic", "aerospace", "journal", "proceedings", "international", "conference", "review",
        "pre-processing", "preprocessing", "number", "items", "item", "using", "based", "via", "per",
    }
)

# Standalone English single words that lack domain specificity on their own,
# but ARE valid components of compound academic phrases (e.g. "customer churn", "customer loyalty",
# "service radius", "payment value", "text reviews"). Never emit them alone as unigrams.
_EN_GENERIC_UNIGRAMS: frozenset[str] = frozenset(
    {
        "customer", "customers", "churn", "loyalty", "retention", "behavior", "behaviour",
        "product", "products", "category", "categories", "payment", "payments", "order", "orders",
        "price", "prices", "retail", "business", "online", "user", "users", "client", "clients",
        "review", "reviews", "text", "score", "scores", "rate", "rates", "ratio", "time", "times",
        "type", "types", "feature", "features", "group", "groups", "service", "services",
        "location", "locations", "distance", "demand", "supply", "network", "safety", "risk",
        "zone", "space", "design", "height", "weight", "load", "metric", "metrics", "process",
        "processing", "prediction", "predicting", "classification", "clustering", "regression",
        "training", "testing", "dataset", "datasets", "variable", "variables", "parameter",
        "parameters", "performance", "accuracy", "precision", "recall", "sample", "samples",
        "strategy", "management", "platform", "algorithm", "algorithms", "framework", "structure",
        "building", "buildings", "vehicle", "vehicles", "flight", "air", "flight", "control",
    }
)

_EN_SEQ_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*)*")
_EN_BOUNDARY_STOPWORDS: frozenset[str] = _EN_STOPWORDS | frozenset(
    {
        "a", "an", "in", "on", "of", "to", "by", "at", "as", "or", "is", "be", "it", "we", "he",
        "she", "they", "our", "its", "my", "your", "no", "so", "if", "up", "out", "off", "per",
        "vs", "etc", "e.g", "i.e", "do", "does", "did", "than", "then", "also", "only", "very",
    }
)

# Strict syntactic function characters that never start/end a self-contained Chinese technical term.
# NOTE: Productive lexical morphemes like 无/最/高/低/中/大/小/新/非/未/多/少/上/下 are intentionally
# NOT blocked at the leading edge so terms like 无人机/无人驾驶航空器/无人机机巢/最终进近/高层建筑/
# 低空起降场/中小型航空器/无障碍物空间 are extracted intact instead of headless fragments!
_ZH_LEADING_BLOCK = frozenset(
    "的了是在和与及对为以等也都将被把从到由向按就而但并或且如若则因故所其之此该本各每应须宜要会已正很较着过呢吗吧啊呀哦嗯类项条款节章篇种次例座台架处件"
)
_ZH_TRAILING_BLOCK = frozenset(
    "的了是在和与及对为以等也都将被把从到由向按就而但并或且如若则因故所其之此该本各每不能应须宜可要会已正很较无非未更最着过呢吗吧啊呀哦嗯内中"
)
# Pure syntactic delimiters for boundary-completeness analysis.
# Intentionally exclude productive morphemes like 应(应急/应用), 要(要求), 本(本条/本质) so chopped
# fragments such as 急救援直升机起降点 / 求包括以下方面 / 条为功能性要求 fail lock-in and get rejected!
_ZH_FREE_BOUNDARY_CHARS = frozenset(
    {"^", "$"} | set("的了是在和与及对为以等也都将被把从到由向按就而但并或且如若则因故所其之此该各每须宜会已正很较可不能")
)
_ZH_EDGE_CHARS = _ZH_LEADING_BLOCK | _ZH_TRAILING_BLOCK
_ZH_ALLOWED_YING_PREFIXES = ("应急", "应用")

# 2-char syntactic discourse connectives / modal verbs that should not start or end a longer compound term
_ZH_STOP_BOUNDARY_2GRAMS: frozenset[str] = frozenset(
    {
        "应当", "必须", "可以", "能够", "需要", "不得", "不应", "不宜", "严禁", "符合", "满足",
        "以及", "同时", "此外", "另外", "因此", "因而", "所以", "然而", "但是", "虽然", "尽管",
        "不仅", "而且", "并且", "或者", "其中", "之间", "之内", "之外", "以上", "以下", "以内",
        "以外", "之后", "之前", "作为", "成为", "属于", "位于", "来自", "用于", "基于", "通过",
        "采用", "利用", "结合", "根据", "按照", "针对", "围绕", "关于", "对于", "随着", "由于",
        "进行", "开展", "实现", "包括", "涉及", "具有", "存在", "下列", "上述", "本条", "有关",
        "相关", "现行", "其他", "一般", "基本", "大于", "小于", "方面", "条文", "要求", "参考",
    }
)

# Pre-extraction scrubbers: replace standard codes, citations, boilerplate clauses, and admin places
# with a delimiter BEFORE slicing Chinese spans so truncated fragments can never be generated.
_SCRUB_STANDARD_INLINE_RE = re.compile(
    r"(?:[TQ]/[A-Za-z][A-Za-z0-9\-]{1,16}|"
    r"DB\s*\d{2,4}(?:/[TZ])?|"
    r"(?:GB(?:/[TZ])?|GJB|JGJ(?:/T)?|CJJ(?:/T)?|JTJ|JTG(?:/T)?|MH(?:/T)?|SL(?:/T)?|HJ(?:/T)?|"
    r"TB(?:/T)?|DL(?:/T)?|SY(?:/T)?|YD(?:/T)?|NB(?:/T)?|QX(?:/T)?|XF(?:/T)?|GA(?:/T)?|CECS|"
    r"CCAR|ISO|IEC|ASTM|ICAO|FAA))\s*[-—–]?\s*(?:\d+|X{2,})(?:[\.\-—–/][A-Za-z0-9X]+)*",
    re.IGNORECASE,
)
_SCRUB_DOC_STRUCT_RE = re.compile(
    r"(?:\[数据表[：:][^\]]*\]|\[插图索引\]|【(?:符号|字符)待核】|https?://\S+|"
    r"《[^》\n]{2,48}》|"
    r"第[一二三四五六七八九十百千0-9]+[章节篇部条款项节]|"
    r"(?:附?表|插?图|附录)\s*[A-Za-z0-9]+(?:[\.\-—–][A-Za-z0-9]+)*)"
)
_SCRUB_BOILERPLATE_RE = re.compile(
    r"(?:均|并)?(?:应|宜|须)?符合(?:国家)?现行(?:国家|行业|地方|有关|相关)?(?:有关)?(?:标准|规范)?|"
    r"(?:均|并)?(?:应|宜|须)?符合(?:下列|本条|有关|相关)(?:规定|要求)|"
    r"强制性工程建设规范|工程建设规范|条文说明|一般规定|基本规定|其他规定|下列规定|有关规定|相关规定|本条规定|规定执行|"
    r"建筑设计防火规范|民用建筑通用规范|消防设施通用规范|建筑防火通用规范"
)
_SCRUB_ADMIN_PLACE_RE = re.compile(
    "|".join(re.escape(p) for p in sorted((p for p in _ZH_ADMIN_PLACES if len(p) >= 2), key=len, reverse=True))
)


def _scrub_text_for_term_extraction(text: str) -> str:
    """Excise standard codes, book titles, boilerplate clauses, and admin places with span delimiters
    so their internal fragments (e.g. 列规定 / 符合下列规 / 现行国家标 / 圳市 / XXXX) never enter n-grams."""
    if not text:
        return ""
    cleaned = _SCRUB_DOC_STRUCT_RE.sub("\n", text)
    cleaned = _SCRUB_STANDARD_INLINE_RE.sub("\n", cleaned)
    cleaned = _SCRUB_BOILERPLATE_RE.sub("\n", cleaned)
    cleaned = _SCRUB_ADMIN_PLACE_RE.sub("\n", cleaned)
    return cleaned

_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_EN_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9\-]{2,}(?:\s+[A-Za-z][A-Za-z0-9\-]{2,}){0,1}\b")
_ZH_INVALID_SECTION_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:(?:\d+(?:\.\d+)*|[一二三四五六七八九十]+)[\.、\s]+)?(?:references|bibliography|acknowledgements?|appendix|参\s*考\s*文\s*献|致\s*谢|附\s*录|作者简介)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 2. Bilingual Cross-Language Concept Alignment Dictionary
#    Keeps ZH & EN nodes SEPARATE while creating semantic bridge links!
# ---------------------------------------------------------------------------

_BILINGUAL_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("vertiport", "vertiports", "垂直起降场", "低空垂直起降场", "低空起降场", "起降场", "eVTOL起降场", "eVTOL 起降场", "起降设施"),
    ("evtol", "e-vtol", "电动垂直起降航空器", "电动垂直起降飞行器", "垂直起降航空器", "低空飞行器"),
    ("uav", "uavs", "drone", "drones", "无人机", "民用无人驾驶航空器", "无人驾驶航空器"),
    ("aam", "advanced air mobility", "先进空中交通", "先进空中出行"),
    ("uam", "urban air mobility", "城市空中交通", "低空交通", "低空出行"),
    ("utm", "uas traffic management", "无人机交通管理", "低空交通管理", "空域管理", "空中交通管理"),
    ("bvlos", "超视距", "超视距飞行", "超视距运行"),
    ("service radius", "服务半径", "覆盖半径", "可达半径"),
    ("accessibility", "可达性", "空间可达性", "交通可达性", "步行可达性"),
    ("resilience", "urban resilience", "韧性", "城市韧性", "空间韧性", "防灾韧性"),
    ("space syntax", "空间句法", "句法分析", "路网整合度", "整合度"),
    ("gis", "geographic information system", "地理信息系统", "空间分析"),
    ("poi", "point of interest", "兴趣点", "公共服务设施"),
    ("dem", "digital elevation model", "数字高程模型", "地形高程"),
    ("swmm", "storm water management model", "雨洪模型", "暴雨洪水管理模型", "水动力模型"),
    ("flood", "urban flood", "flooding", "城市内涝", "内涝", "洪涝灾害", "暴雨内涝"),
    ("machine learning", "机器学习", "深度学习", "deep learning"),
    ("topic modelling", "topic modeling", "lda", "latent dirichlet allocation", "主题模型", "主题建模"),
    ("xgboost", "随机森林", "random forest", "梯度提升"),
    ("heuristic", "heuristic algorithm", "启发式算法", "遗传算法", "genetic algorithm", "alns"),
    ("petri net", "stochastic petri net", "随机petri网", "随机 petri 网", "petri网"),
    ("emergency", "emergency rescue", "应急救援", "应急响应", "应急避难", "应急避难场所", "避难层", "避难间"),
    ("fire safety", "消防安全", "消防车", "防火分区", "防火墙", "耐火极限", "安全出口", "疏散出口", "防火间距"),
    ("demand", "demand allocation", "需求分配", "需求覆盖", "需求点", "供需匹配"),
    ("low-altitude economy", "low altitude economy", "低空经济", "低空物流", "低空文旅"),
    ("customer churn", "churn", "客户流失", "用户流失"),
    ("e-commerce", "ecommerce", "电子商务", "电商"),
)


@lru_cache(maxsize=8192)
def is_noise_academic_term(raw: str | None) -> bool:
    """Return True if a term is a technical standard code, chart/table/clause reference,
    regulation title, standalone administrative region/government agency, numeric unit, or stopword."""
    text = re.sub(r"\s+", " ", (raw or "")).strip()
    if len(text) < 2 or len(text) > 40:
        return True
    lower = text.casefold()
    # Reject repeated single-character placeholders in both CJK and Latin (e.g. "XXXX", "aaaa", "一一")
    compact_alnum = re.sub(r"[\s\-_/]+", "", lower)
    if len(compact_alnum) >= 2 and len(set(compact_alnum)) == 1:
        return True
    if text in _ZH_STOPWORDS or lower in _EN_STOPWORDS:
        return True
    if _ZH_BOILERPLATE_CLAUSE_RE.match(text):
        return True
    if text in _ZH_ADMIN_PLACE_SUFFIXES:
        return True
    # Reject isolated generic English unigrams (keep compound phrases like "customer churn"!)
    if " " not in text and lower in _EN_GENERIC_UNIGRAMS:
        return True
    if _STANDARD_CODE_RE.match(text):
        return True
    if _DOC_REF_CODE_RE.match(text):
        return True
    if _GOV_DISPATCH_NUM_RE.search(text):
        return True
    if _BOOK_TITLE_RE.match(text):
        return True
    if _WATERMARK_NOISE_RE.search(text):
        return True
    if _YEAR_ARTIFACT_RE.match(text):
        return True
    if _NUMERIC_UNIT_RE.match(text):
        return True
    if text in _ZH_ADMIN_PLACES or lower in _EN_ADMIN_PLACES:
        return True
    if _GOV_AGENCY_SUFFIX_RE.search(text):
        return True
    stripped_ver = _TRAILING_VERSION_PAREN_RE.sub("", text).strip()
    if _DOC_TITLE_SUFFIX_RE.search(stripped_ver) and len(stripped_ver) >= 4:
        return True
    # Pure digits / punctuation / units
    if re.fullmatch(r"[\d\.\-\s%°km㎡m²/]+", text, re.IGNORECASE):
        return True
    # Filter overly generic single-char or punctuation-polluted fragments
    if text.startswith(("《", "〈", "第")) and any(ch.isdigit() for ch in text):
        return True
    return False


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _has_latin(text: str) -> bool:
    return any(("a" <= ch.lower() <= "z") for ch in text)


def _norm_key(text: str) -> str:
    return re.sub(r"[\s\-_]+", "", text.casefold())


def find_bilingual_bridge_pairs(
    node_ids: list[str],
    node_labels: dict[str, str],
    embeddings: dict[str, list[float]] | None = None,
    cosine_threshold: float = 0.76,
) -> list[tuple[str, str, float]]:
    """Detect semantically equivalent or closely aligned Chinese-English node pairs
    using (1) domain bilingual lexicon alignment and (2) multilingual bge-m3 embedding cosine similarity.
    Returns list of (u, v, bridge_weight) keeping both nodes independent!"""
    bridges: dict[tuple[str, str], float] = {}

    # 1. Domain bilingual lexicon matching
    group_members: dict[int, list[str]] = defaultdict(list)
    norm_to_groups: dict[str, list[int]] = defaultdict(list)
    for g_idx, group in enumerate(_BILINGUAL_CONCEPT_GROUPS):
        for alias in group:
            norm_to_groups[_norm_key(alias)].append(g_idx)

    for nid in node_ids:
        label = node_labels.get(nid, "")
        nk = _norm_key(label)
        matched_groups = norm_to_groups.get(nk)
        if not matched_groups:
            # Soft substring match for explicit multi-word aliases >= 4 chars
            for g_idx, group in enumerate(_BILINGUAL_CONCEPT_GROUPS):
                for alias in group:
                    ak = _norm_key(alias)
                    if len(ak) >= 4 and (ak == nk or (len(nk) >= 4 and (ak in nk or nk in ak))):
                        group_members[g_idx].append(nid)
                        break
        else:
            for g_idx in matched_groups:
                group_members[g_idx].append(nid)

    for members in group_members.values():
        uniq = list(dict.fromkeys(members))
        if len(uniq) < 2:
            continue
        for u, v in itertools.combinations(uniq[:10], 2):
            lu = node_labels.get(u, "")
            lv = node_labels.get(v, "")
            # Prioritize cross-language or tight domain synonym bridges
            is_cross_lang = (_has_cjk(lu) != _has_cjk(lv)) or (_has_latin(lu) != _has_latin(lv))
            pair = (u, v) if u < v else (v, u)
            bridges[pair] = max(bridges.get(pair, 0.0), 2.5 if is_cross_lang else 1.8)

    # 2. Multilingual bge-m3 embedding cosine similarity bridge (NumPy vectorized BLAS matmul)
    if embeddings:
        vec_ids: list[str] = []
        raw_vecs: list[list[float]] = []
        expected_dim = 0
        for nid in node_ids:
            vec = embeddings.get(nid)
            if not vec:
                continue
            if expected_dim == 0:
                expected_dim = len(vec)
            if len(vec) != expected_dim:
                continue
            vec_ids.append(nid)
            raw_vecs.append(vec)
            if len(vec_ids) >= 220:
                break
        if len(vec_ids) >= 2:
            mat = np.asarray(raw_vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            valid_mask = norms[:, 0] > 1e-9
            if int(valid_mask.sum()) >= 2:
                mat = mat[valid_mask] / norms[valid_mask]
                vec_ids = [vid for vid, ok in zip(vec_ids, valid_mask) if ok]
                sim_mat = mat @ mat.T
                cjk_flags = [_has_cjk(node_labels.get(vid, "")) for vid in vec_ids]
                n_vec = len(vec_ids)
                for i in range(n_vec):
                    u = vec_ids[i]
                    u_cjk = cjk_flags[i]
                    row = sim_mat[i]
                    best_matches: list[tuple[float, str]] = []
                    for j in range(i + 1, n_vec):
                        thresh = cosine_threshold if (u_cjk != cjk_flags[j]) else 0.85
                        sim = float(row[j])
                        if sim >= thresh:
                            best_matches.append((sim, vec_ids[j]))
                    if best_matches:
                        best_matches.sort(reverse=True)
                        for sim, v in best_matches[:3]:
                            pair = (u, v) if u < v else (v, u)
                            bridges[pair] = max(bridges.get(pair, 0.0), round(sim * 3.0, 3))

    return [(u, v, w) for (u, v), w in bridges.items()]


@dataclass
class NetworkAnalyticsResult:
    node_metrics: dict[str, dict[str, Any]]
    communities: list[KGCommunityOut]
    community_count: int
    modularity_q: float
    density: float
    avg_clustering: float
    tier_counts: dict[str, int]


def _minmax_norm(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    if hi - lo <= 1e-12:
        return {k: (1.0 if hi > 0 else 0.0) for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def _consolidate_macro_communities(
    G: nx.Graph,
    raw_communities: list[set[str]],
    node_types: dict[str, str],
    node_weights: dict[str, float],
    target_min: int = 5,
    target_max: int = 8,
) -> list[set[str]]:
    """VOSviewer / Microsoft GraphRAG inspired macro-community consolidation:
    Eliminates fragmented 1-3 node singleton islands by merging small communities
    into their most strongly connected macro-community (or shared entity_type fallback),
    yielding a clean, paper-interpretable 5-8 thematic cluster partition."""
    n = G.number_of_nodes()
    if n <= 6 or len(raw_communities) <= 1:
        return raw_communities

    comms = [set(c) for c in raw_communities if c]
    comms.sort(key=lambda c: (len(c), sum(node_weights.get(x, 1.0) for x in c)), reverse=True)

    # Determine adaptive minimum cluster size (like VOSviewer min_cluster_size)
    min_cluster_size = max(3, min(8, n // 16))

    # First pass: keep top macro clusters (up to target_max) that meet min_cluster_size
    macro: list[set[str]] = []
    small: list[set[str]] = []
    for c in comms:
        if len(c) >= min_cluster_size and len(macro) < target_max:
            macro.append(set(c))
        else:
            small.append(set(c))

    # Ensure at least min(target_min, len(comms)) macro communities when graph is moderately sized
    while len(macro) < min(target_min, len(comms)) and small:
        macro.append(small.pop(0))

    if not macro:
        return [set(G.nodes())]

    # Precompute dominant entity_type per macro community for fallback alignment of isolated small fragments
    def _dominant_type(nodes_set: set[str]) -> str:
        cnt = Counter(node_types.get(nid, "") for nid in nodes_set if node_types.get(nid))
        return cnt.most_common(1)[0][0] if cnt else ""

    for frag in small:
        best_idx = -1
        best_weight = 0.0
        for idx, m_comm in enumerate(macro):
            link_w = 0.0
            for u in frag:
                for v in G.neighbors(u):
                    if v in m_comm:
                        link_w += float(G[u][v].get("weight", 1.0))
            if link_w > best_weight:
                best_weight = link_w
                best_idx = idx

        if best_idx < 0:
            # Fallback: match dominant semantic entity_type, then smallest macro cluster for visual balance
            frag_type = _dominant_type(frag)
            type_matches = [idx for idx, m_comm in enumerate(macro) if frag_type and _dominant_type(m_comm) == frag_type]
            if type_matches:
                best_idx = min(type_matches, key=lambda idx: len(macro[idx]))
            else:
                best_idx = min(range(len(macro)), key=lambda idx: len(macro[idx]))

        macro[best_idx].update(frag)

    macro.sort(key=lambda c: (len(c), sum(node_weights.get(x, 1.0) for x in c)), reverse=True)
    return macro


def compute_network_analytics(
    node_ids: list[str],
    node_labels: dict[str, str],
    node_types: dict[str, str],
    node_weights: dict[str, float],
    edges: list[tuple[str, str, float]],
    target_max_communities: int = 8,
) -> NetworkAnalyticsResult:
    """Compute publishable graph-theoretic metrics using NetworkX:
    - Adaptive Louvain modularity community detection + VOSviewer-style macro consolidation (5-8 clusters)
    - Newman-Girvan Modularity Q
    - Degree, Weighted Degree, PageRank (alpha=0.85), Betweenness Centrality, k-core Shell
    - Borgatti-Everett inspired 4-tier Core-Periphery stratification
    """
    if not node_ids:
        return NetworkAnalyticsResult(
            node_metrics={},
            communities=[],
            community_count=0,
            modularity_q=0.0,
            density=0.0,
            avg_clustering=0.0,
            tier_counts={"core": 0, "semicore": 0, "semiperiphery": 0, "periphery": 0},
        )

    G = nx.Graph()
    for nid in node_ids:
        G.add_node(nid)
    for u, v, w in edges:
        if u == v or u not in G or v not in G:
            continue
        weight = max(1e-6, float(w))
        if G.has_edge(u, v):
            G[u][v]["weight"] += weight
        else:
            G.add_edge(u, v, weight=weight)

    degree_map = {nid: int(G.degree(nid)) for nid in node_ids}
    wdegree_map = {nid: float(G.degree(nid, weight="weight")) for nid in node_ids}

    if G.number_of_edges() > 0:
        try:
            pagerank_map = nx.pagerank(G, alpha=0.85, weight="weight", max_iter=100)
        except Exception:
            inv_n = 1.0 / max(1, len(node_ids))
            pagerank_map = {nid: inv_n for nid in node_ids}
        try:
            k_sample = None if len(node_ids) <= 260 else 120
            betweenness_map = nx.betweenness_centrality(G, k=k_sample, normalized=True, seed=42)
        except Exception:
            betweenness_map = {nid: 0.0 for nid in node_ids}
        try:
            kcore_map = nx.core_number(G)
        except Exception:
            kcore_map = {nid: degree_map[nid] for nid in node_ids}
        density = float(nx.density(G))
        try:
            avg_clustering = float(nx.average_clustering(G, weight="weight"))
        except Exception:
            avg_clustering = 0.0
    else:
        inv_n = 1.0 / max(1, len(node_ids))
        pagerank_map = {nid: inv_n for nid in node_ids}
        betweenness_map = {nid: 0.0 for nid in node_ids}
        kcore_map = {nid: 0 for nid in node_ids}
        density = 0.0
        avg_clustering = 0.0

    # Adaptive Louvain community detection + macro consolidation (never 200 tiny singletons!)
    raw_communities: list[set[str]] = []
    modularity_q = 0.0
    if G.number_of_edges() > 0 and len(node_ids) >= 2:
        try:
            # Try slightly coarser resolution (0.75) first for macroscopic thematic cohesion
            raw_communities = [
                set(c)
                for c in nx.community.louvain_communities(G, weight="weight", resolution=0.75, seed=42)
                if c
            ]
            raw_communities = _consolidate_macro_communities(
                G,
                raw_communities,
                node_types=node_types,
                node_weights=node_weights,
                target_min=min(5, max(2, len(node_ids) // 8)),
                target_max=target_max_communities,
            )
            if len(raw_communities) >= 1:
                modularity_q = float(nx.community.modularity(G, raw_communities, weight="weight"))
        except Exception:
            raw_communities = [set(node_ids)]
            modularity_q = 0.0
    else:
        raw_communities = [set(node_ids)]

    raw_communities.sort(
        key=lambda comm: (len(comm), sum(node_weights.get(nid, 1.0) for nid in comm)),
        reverse=True,
    )

    # Composite coreness score
    log_freq_norm = _minmax_norm({nid: math.log1p(max(0.0, float(node_weights.get(nid, 1.0)))) for nid in node_ids})
    wdeg_norm = _minmax_norm(wdegree_map)
    pr_norm = _minmax_norm({nid: float(pagerank_map.get(nid, 0.0)) for nid in node_ids})
    kcore_norm = _minmax_norm({nid: float(kcore_map.get(nid, 0)) for nid in node_ids})

    composite_map: dict[str, float] = {}
    for nid in node_ids:
        composite_map[nid] = (
            0.35 * log_freq_norm[nid]
            + 0.30 * wdeg_norm[nid]
            + 0.25 * pr_norm[nid]
            + 0.10 * kcore_norm[nid]
        )

    ranked_ids = sorted(
        node_ids,
        key=lambda nid: (composite_map[nid], node_weights.get(nid, 1.0), wdegree_map[nid]),
        reverse=True,
    )
    n = len(ranked_ids)
    if n <= 4:
        core_cut = max(1, n)
        semicore_cut = n
        semiperiph_cut = n
    elif n <= 12:
        core_cut = max(2, round(n * 0.2))
        semicore_cut = max(core_cut + 1, round(n * 0.5))
        semiperiph_cut = max(semicore_cut + 1, round(n * 0.8))
    else:
        core_cut = max(3, min(10, round(n * 0.13)))
        semicore_cut = max(core_cut + 2, round(n * 0.38))
        semiperiph_cut = max(semicore_cut + 3, round(n * 0.70))

    tier_map: dict[str, str] = {}
    tier_counts = {"core": 0, "semicore": 0, "semiperiphery": 0, "periphery": 0}
    for idx, nid in enumerate(ranked_ids):
        if idx < core_cut:
            tier = "core"
        elif idx < semicore_cut:
            tier = "semicore"
        elif idx < semiperiph_cut:
            tier = "semiperiphery"
        else:
            tier = "periphery"
        tier_map[nid] = tier
        tier_counts[tier] += 1

    comm_id_map: dict[str, int] = {}
    comm_label_map: dict[str, str] = {}
    community_summaries: list[KGCommunityOut] = []

    for cid, comm_nodes in enumerate(raw_communities):
        ordered_members = sorted(
            comm_nodes,
            key=lambda nid: (composite_map.get(nid, 0.0), node_weights.get(nid, 1.0)),
            reverse=True,
        )
        hub_id = ordered_members[0]
        hub_name = node_labels.get(hub_id, hub_id)
        type_counter = Counter(node_types.get(nid, "") for nid in ordered_members if node_types.get(nid))
        dominant_type = type_counter.most_common(1)[0][0] if type_counter else "主题集群"
        top_names = [node_labels.get(nid, nid) for nid in ordered_members[:4]]
        if len(top_names) >= 2 and len(top_names[0]) + len(top_names[1]) <= 12:
            label = f"{top_names[0]} · {top_names[1]}"
        else:
            label = hub_name[:16]

        for nid in comm_nodes:
            comm_id_map[nid] = cid
            comm_label_map[nid] = label

        community_summaries.append(
            KGCommunityOut(
                id=cid,
                label=label,
                size=len(comm_nodes),
                hub_entity=hub_name,
                dominant_type=dominant_type,
                top_entities=top_names,
            )
        )

    node_metrics: dict[str, dict[str, Any]] = {}
    for nid in node_ids:
        node_metrics[nid] = {
            "degree": degree_map[nid],
            "weighted_degree": round(wdegree_map[nid], 3),
            "pagerank": round(float(pagerank_map.get(nid, 0.0)), 6),
            "betweenness": round(float(betweenness_map.get(nid, 0.0)), 6),
            "k_core": int(kcore_map.get(nid, 0)),
            "composite_score": round(float(composite_map.get(nid, 0.0)), 4),
            "tier": tier_map[nid],
            "community_id": comm_id_map.get(nid, 0),
            "community_label": comm_label_map.get(nid, ""),
        }

    return NetworkAnalyticsResult(
        node_metrics=node_metrics,
        communities=community_summaries,
        community_count=len(community_summaries),
        modularity_q=round(modularity_q, 4),
        density=round(density, 4),
        avg_clustering=round(avg_clustering, 4),
        tier_counts=tier_counts,
    )


def _is_valid_zh_phrase(phrase: str) -> bool:
    if not (2 <= len(phrase) <= 10):
        return False
    if is_noise_academic_term(phrase):
        return False
    if phrase[0] in _ZH_LEADING_BLOCK or phrase[-1] in _ZH_TRAILING_BLOCK:
        return False
    if len(set(phrase)) == 1:
        return False
    return True


def _neighbor_side_locked(nbrs: Counter[str], total: int) -> tuple[bool, float, float]:
    """Evaluate whether one boundary side (left or right) of a Chinese n-gram is lexically locked
    to a fixed adjacent character (indicating a chopped sub-word fragment such as 人驾驶航空器,
    直起降航空器, 垂直起降航空, 人机机巢, 终进近, 圳市, 防火分, 建筑屋, 电设备, 二级起降).

    Returns (is_locked, free_boundary_ratio, shannon_entropy).
    """
    if total <= 0 or not nbrs:
        return False, 1.0, 2.0
    free_cnt = 0
    bound_counts: list[int] = []
    entropy = 0.0
    for ch, cnt in nbrs.items():
        p = cnt / total
        if p > 0.0:
            entropy -= p * math.log2(p)
        if ch in _ZH_FREE_BOUNDARY_CHARS:
            free_cnt += cnt
        else:
            bound_counts.append(cnt)
    free_ratio = free_cnt / total
    if not bound_counts:
        return False, free_ratio, entropy
    bound_counts.sort(reverse=True)
    top1_ratio = bound_counts[0] / total
    top2_ratio = sum(bound_counts[:2]) / total

    # 1. Single-character deterministic lock-in (>=62% glued to the exact same non-boundary char)
    if total >= 2 and bound_counts[0] >= 2 and top1_ratio >= 0.62:
        return True, free_ratio, entropy
    # 2. Zero free-boundary occurrences with only 1-2 bound continuations (e.g. 无人机机巢布 -> 设/局)
    if total >= 2 and free_ratio == 0.0 and len(bound_counts) <= 2:
        return True, free_ratio, entropy
    # 3. Tight multi-character lock-in with almost zero free boundaries (e.g. 建筑屋 -> 顶/面,
    #    二级起降 -> 场/点, 电设备 -> 充/配/用/供)
    if total >= 4 and free_ratio < 0.08:
        if top2_ratio >= 0.78:
            return True, free_ratio, entropy
        if entropy < 1.35 and top1_ratio >= 0.42:
            return True, free_ratio, entropy
    return False, free_ratio, entropy


def _is_boundary_complete_zh_phrase(
    total: int,
    left_nbrs: Counter[str],
    right_nbrs: Counter[str],
) -> bool:
    """Return True iff a statistically extracted Chinese n-gram has free lexical boundaries
    on both left and right sides (Accessor Variety / Branching Entropy completeness check)."""
    if total < 2:
        return True
    left_locked, left_free, left_ent = _neighbor_side_locked(left_nbrs, total)
    if left_locked:
        return False
    right_locked, right_free, right_ent = _neighbor_side_locked(right_nbrs, total)
    if right_locked:
        return False
    # 3. Pure interior splice: virtually never appears at a free boundary on EITHER side
    if total >= 3 and left_free < 0.06 and right_free < 0.06 and (left_ent < 1.8 or right_ent < 1.8):
        return False
    return True


async def load_authorized_kg_seeds(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    *,
    scoped_doc_ids: set[str],
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
    include_embeddings: bool = True,
) -> tuple[list[str], dict[str, list[float]], str]:
    """Load scope-authorized, provenance-verified KGEntity seed terms & embeddings.

    Security & provenance invariants (aligned with knowledge_graph._has_current_provenance):
      1. Every source_doc_id of an entity must be visible to the current viewer in this workspace
         (prevents leaking hidden/unapproved/other-workspace terms).
      2. At least one source_doc_id must intersect the currently scoped documents (project/exclusions).
      3. Every source_doc_id must still have live DocumentChunk ownership (no stale/deleted provenance).
      4. Every entity name must pass ``is_noise_academic_term``.
    """
    if not scoped_doc_ids:
        return [], {}, "empty"

    viewer_docs = await load_analysis_documents(
        db,
        workspace_id,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    viewer_visible_ids = {str(d.id) for d in viewer_docs}
    if not viewer_visible_ids:
        return [], {}, "empty"

    stmt = (
        select(KGEntity)
        .where(KGEntity.workspace_id == workspace_id)
        .order_by(KGEntity.mention_count.desc(), KGEntity.created_at.asc())
        .execution_options(populate_existing=True)
    )
    if not include_embeddings:
        stmt = stmt.options(defer(KGEntity.embedding))
    raw_entities = list((await db.scalars(stmt)).all())
    if not raw_entities:
        return [], {}, "empty"

    # Pre-filter by viewer authorization + scope intersection before querying chunk owners
    candidate_entities: list[KGEntity] = []
    chunk_ids_to_check: set[uuid.UUID] = set()
    for ent in raw_entities:
        if not ent.name or is_noise_academic_term(ent.name):
            continue
        ent_docs = {str(x) for x in (ent.source_doc_ids or []) if x}
        if not ent_docs or not (ent_docs <= viewer_visible_ids) or not (ent_docs & scoped_doc_ids):
            continue
        candidate_entities.append(ent)
        for cid in ent.source_chunk_ids or []:
            try:
                chunk_ids_to_check.add(uuid.UUID(str(cid)))
            except ValueError:
                continue

    if not candidate_entities or not chunk_ids_to_check:
        return [], {}, "empty"

    chunk_owners: dict[str, str] = {}
    ids_list = list(chunk_ids_to_check)
    for offset in range(0, len(ids_list), 5000):
        rows = await db.execute(
            select(DocumentChunk.id, DocumentChunk.document_id).where(
                DocumentChunk.id.in_(ids_list[offset : offset + 5000])
            )
        )
        chunk_owners.update((str(cid), str(did)) for cid, did in rows.all())

    seed_terms: list[str] = []
    seed_embeddings: dict[str, list[float]] = {}
    sig_parts: list[str] = []
    for ent in candidate_entities:
        ent_docs = {str(x) for x in (ent.source_doc_ids or []) if x}
        ent_chunks = {str(x) for x in (ent.source_chunk_ids or []) if x}
        if not ent_chunks or {chunk_owners.get(cid) for cid in ent_chunks} != ent_docs:
            continue
        name = ent.name.strip()
        seed_terms.append(name)
        sig_parts.append(f"{ent.id}:{name}")
        if include_embeddings and ent.embedding is not None:
            try:
                vec = [float(x) for x in list(ent.embedding)]
                if vec:
                    seed_embeddings[name.casefold()] = vec
            except TypeError:
                pass

    seed_sig = hashlib.sha256("|".join(sorted(sig_parts)).encode("utf-8")).hexdigest()[:16] if sig_parts else "empty"
    return seed_terms, seed_embeddings, seed_sig


def _extract_candidate_terms_from_corpus(
    chunk_records: list[tuple[str, str, str]],
    seed_entities: list[str],
    top_n: int = 56,
    min_freq: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    """Scientifically grounded bilingual term extraction with pre-scrubbing of boilerplate/standards/places,
    Chinese Left/Right Branching Entropy boundary completeness verification, and C-Value nested-phrase
    pruning (Frantzi et al., 2000)."""
    if not chunk_records:
        return [], {}

    total_docs = max(1, len({doc_id for _, doc_id, _ in chunk_records}))

    cleaned_seed_pairs: list[tuple[str, str]] = []
    seed_seen: set[str] = set()
    for raw_seed in sorted(seed_entities, key=len, reverse=True):
        s = re.sub(r"\s+", " ", (raw_seed or "")).strip()
        if not (2 <= len(s) <= 24) or is_noise_academic_term(s):
            continue
        key = s.casefold()
        if key in seed_seen:
            continue
        seed_seen.add(key)
        cleaned_seed_pairs.append((s, key))

    term_tf: Counter[str] = Counter()
    term_docs: dict[str, set[str]] = defaultdict(set)
    term_chunks: dict[str, set[str]] = defaultdict(set)
    term_source: dict[str, str] = {}
    term_display: dict[str, str] = {}

    lead_block = _ZH_LEADING_BLOCK
    trail_block = _ZH_TRAILING_BLOCK
    zh_stops = _ZH_STOPWORDS
    stop_2g = _ZH_STOP_BOUNDARY_2GRAMS

    zh_tf: Counter[str] = Counter()
    zh_docs: dict[str, set[str]] = defaultdict(set)
    zh_chunks: dict[str, set[str]] = defaultdict(set)
    cjk_spans: list[str] = []

    for chunk_id, doc_id, text in chunk_records:
        if not text:
            continue
        scrubbed = _scrub_text_for_term_extraction(text)
        text_lower = scrubbed.casefold()

        for seed, seed_key in cleaned_seed_pairs:
            if seed_key in text_lower:
                cnt = text_lower.count(seed_key)
                term_tf[seed_key] += cnt
                term_docs[seed_key].add(doc_id)
                term_chunks[seed_key].add(chunk_id)
                term_source[seed_key] = "kg_entity"
                term_display.setdefault(seed_key, seed)

        for span_match in _CJK_SPAN_RE.finditer(scrubbed):
            span = span_match.group(0)
            span_len = len(span)
            cjk_spans.append(span)
            max_k = min(10, span_len)
            for k in range(2, max_k + 1):
                end_limit = span_len - k + 1
                for i in range(end_limit):
                    first_ch = span[i]
                    if first_ch in lead_block:
                        if not (first_ch == "应" and span[i : i + 2] in _ZH_ALLOWED_YING_PREFIXES):
                            continue
                    last_ch = span[i + k - 1]
                    if last_ch in trail_block:
                        continue
                    gram = span[i : i + k]
                    if gram in zh_stops:
                        continue
                    if k == 2 and first_ch == last_ch:
                        continue
                    if k >= 3 and (gram[:2] in stop_2g or gram[-2:] in stop_2g):
                        continue
                    zh_tf[gram] += 1
                    zh_docs[gram].add(doc_id)
                    zh_chunks[gram].add(chunk_id)

        # Sliding-window English compound phrase extraction (2-gram & 3-gram + specific unigrams)
        # Prevents greedy non-overlapping regex from splitting "customer churn" into "customer" + "churn".
        for seq_match in _EN_SEQ_RE.finditer(scrubbed):
            raw_tokens = seq_match.group(0).split()
            segments: list[list[str]] = []
            cur_seg: list[str] = []
            for tok in raw_tokens:
                tl = tok.lower()
                if len(tok) < 2 or tl in _EN_BOUNDARY_STOPWORDS or tok.isdigit():
                    if cur_seg:
                        segments.append(cur_seg)
                        cur_seg = []
                else:
                    cur_seg.append(tok)
            if cur_seg:
                segments.append(cur_seg)

            for seg in segments:
                seg_len = len(seg)
                for n in (2, 3):
                    if seg_len < n:
                        continue
                    for i in range(0, seg_len - n + 1):
                        raw_phrase = " ".join(seg[i : i + n])
                        key = raw_phrase.lower()
                        if is_noise_academic_term(raw_phrase) or is_noise_academic_term(key):
                            continue
                        display = raw_phrase if any(ch.isupper() for ch in raw_phrase) else key
                        term_tf[key] += 1
                        term_docs[key].add(doc_id)
                        term_chunks[key].add(chunk_id)
                        term_source.setdefault(key, "term_extraction")
                        term_display.setdefault(key, display)

                for tok in seg:
                    tl = tok.lower()
                    if len(tok) < 3 or tl in _EN_GENERIC_UNIGRAMS or tl in _EN_STOPWORDS:
                        continue
                    if is_noise_academic_term(tok) or is_noise_academic_term(tl):
                        continue
                    display = tok if any(ch.isupper() for ch in tok) else tl
                    term_tf[tl] += 1
                    term_docs[tl].add(doc_id)
                    term_chunks[tl].add(chunk_id)
                    term_source.setdefault(tl, "term_extraction")
                    term_display.setdefault(tl, display)

    # Pass 2: Left/Right Branching Entropy & Lock-in verification on frequent non-seed CJK grams.
    # Eliminates chopped sub-word fragments (人驾驶航空器, 直起降航空器, 垂直起降航空, 人机机巢,
    # 终进近, 圳市, 防火分, 建筑屋, 电设备, 二级起降, 现行国家标, etc.) mathematically!
    zh_freq_floor = max(2, min_freq)
    frequent_zh = {
        g
        for g, f in zh_tf.items()
        if f >= zh_freq_floor and g not in seed_seen and not is_noise_academic_term(g)
    }
    if len(frequent_zh) < min(20, top_n) and zh_freq_floor > 1:
        frequent_zh = {
            g
            for g, f in zh_tf.items()
            if f >= 1 and g not in seed_seen and not is_noise_academic_term(g)
        }

    if frequent_zh:
        left_nbrs: dict[str, Counter[str]] = defaultdict(Counter)
        right_nbrs: dict[str, Counter[str]] = defaultdict(Counter)
        max_len_freq = max(len(g) for g in frequent_zh)
        for span in cjk_spans:
            span_len = len(span)
            max_k = min(max_len_freq, span_len)
            for k in range(2, max_k + 1):
                end_limit = span_len - k + 1
                for i in range(end_limit):
                    gram = span[i : i + k]
                    if gram in frequent_zh:
                        left_ch = span[i - 1] if i > 0 else "^"
                        right_ch = span[i + k] if i + k < span_len else "$"
                        left_nbrs[gram][left_ch] += 1
                        right_nbrs[gram][right_ch] += 1

        for gram in frequent_zh:
            f = zh_tf[gram]
            if not _is_boundary_complete_zh_phrase(f, left_nbrs[gram], right_nbrs[gram]):
                continue
            term_tf[gram] = f
            term_docs[gram] = zh_docs[gram]
            term_chunks[gram] = zh_chunks[gram]
            term_source.setdefault(gram, "term_extraction")
            term_display.setdefault(gram, gram)

    effective_min_freq = min_freq
    candidates = [
        k
        for k, f in term_tf.items()
        if f >= effective_min_freq
        and not (len(set(k)) == 1)
        and not is_noise_academic_term(term_display.get(k, k))
    ]
    if len(candidates) < min(12, top_n) and effective_min_freq > 1:
        candidates = [
            k
            for k, f in term_tf.items()
            if f >= 1
            and not (len(set(k)) == 1)
            and not is_noise_academic_term(term_display.get(k, k))
        ]

    if not candidates:
        return [], {}

    candidates.sort(
        key=lambda k: (
            1 if term_source.get(k) == "kg_entity" else 0,
            term_tf[k] * math.log2(max(2.0, len(k))),
            len(k),
        ),
        reverse=True,
    )
    pool = candidates[:600]
    pool_set = set(pool)

    super_counts: dict[str, list[int]] = defaultdict(list)
    for longer in sorted(pool, key=len, reverse=True):
        f_long = term_tf[longer]
        l_len = len(longer)
        if l_len <= 2:
            continue
        if all("\u4e00" <= ch <= "\u9fff" for ch in longer):
            for k in range(2, l_len):
                for i in range(0, l_len - k + 1):
                    sub = longer[i : i + k]
                    if sub in pool_set and sub != longer:
                        super_counts[sub].append(f_long)
        elif " " in longer:
            long_parts = longer.split()
            for part in long_parts:
                if part in pool_set and part != longer:
                    super_counts[part].append(f_long)
            # Also record nested 2-gram coverage inside 3-gram phrases
            if len(long_parts) >= 3:
                for i in range(len(long_parts) - 1):
                    sub2 = f"{long_parts[i]} {long_parts[i + 1]}"
                    if sub2 in pool_set and sub2 != longer:
                        super_counts[sub2].append(f_long)

    scored_terms: list[dict[str, Any]] = []
    for key in pool:
        tf = term_tf[key]
        df = len(term_docs[key])
        cf = len(term_chunks[key])
        is_seed = term_source.get(key) == "kg_entity"
        is_en_unigram = (not _has_cjk(key)) and (" " not in key)
        is_en_compound = (not _has_cjk(key)) and (" " in key)
        is_acronym = is_en_unigram and term_display.get(key, key).isupper() and len(key) <= 8

        supers = super_counts.get(key, [])
        if supers:
            avg_super_tf = sum(supers) / len(supers)
            max_super_tf = max(supers)
            total_super_tf = sum(supers)
            if is_en_unigram and not is_acronym:
                # Prune standalone English single words heavily subsumed by compound phrases
                # (e.g. "customer" / "churn" subsumed by "customer churn" / "customer retention")
                if max_super_tf >= tf * 0.35 or total_super_tf >= tf * 0.55:
                    continue
                independent_tf = max(0.5, tf - max(avg_super_tf, max_super_tf * 0.85))
                c_factor = math.log2(max(2.0, len(key))) * independent_tf
            elif not is_seed:
                independent_tf = tf - max(avg_super_tf, max_super_tf * 0.85)
                if independent_tf < max(1.0, tf * 0.32):
                    continue
                c_factor = math.log2(max(2.0, len(key))) * max(0.5, independent_tf)
            else:
                c_factor = math.log2(max(2.0, len(key))) * tf
        else:
            c_factor = math.log2(max(2.0, len(key))) * tf

        idf = math.log((total_docs + 1.5) / (df + 0.5)) + 1.0
        tfidf = round(math.log1p(tf) * idf, 4)
        compound_boost = 1.25 if is_en_compound else 1.0
        salience = math.log1p(c_factor) * idf * (1.35 if is_seed else 1.0) * compound_boost
        scored_terms.append(
            {
                "key": key,
                "term": term_display.get(key, key),
                "frequency": int(tf),
                "doc_frequency": int(df),
                "chunk_frequency": int(cf),
                "tfidf": tfidf,
                "salience": salience,
                "source": term_source.get(key, "term_extraction"),
                "doc_ids": sorted(term_docs[key]),
            }
        )

    scored_terms.sort(
        key=lambda item: (item["salience"], item["frequency"], item["chunk_frequency"]),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    selected_chunks_map: dict[str, set[str]] = {}
    for item in scored_terms:
        if len(selected) >= top_n:
            break
        key = item["key"]
        ch_set = term_chunks[key]
        redundant = False
        for prev in selected:
            prev_key = prev["key"]
            if key in prev_key or prev_key in key:
                prev_ch = selected_chunks_map[prev_key]
                overlap = len(ch_set & prev_ch) / max(1, min(len(ch_set), len(prev_ch)))
                if overlap >= 0.82:
                    redundant = True
                    break
        if redundant:
            continue
        selected.append(item)
        selected_chunks_map[key] = ch_set

    return selected, selected_chunks_map


async def build_workspace_cooccurrence_network(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    top_n: int = 56,
    min_freq: int = 2,
    min_cooccurrence: int = 1,
    project_id: uuid.UUID | None = None,
    exclude_doc_ids: set[str] | None = None,
    scope_doc_ids: list[uuid.UUID] | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
) -> CooccurrenceNetworkOut:
    """Build a publishable bibliometric Term-Frequency & Topic Co-occurrence Core-Periphery Network
    with academic noise filtering, bilingual semantic bridging, corpus scope filtering, and macro Louvain clustering."""
    top_n = max(10, min(120, int(top_n)))
    min_freq = max(1, min(50, int(min_freq)))
    min_cooccurrence = max(1, min(50, int(min_cooccurrence)))

    docs = await load_analysis_documents(
        db,
        workspace_id,
        project_id=project_id,
        exclude_doc_ids=exclude_doc_ids,
        scope_doc_ids=scope_doc_ids,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    if not docs:
        return CooccurrenceNetworkOut(
            nodes=[],
            edges=[],
            communities=[],
            meta=CooccurrenceMetaOut(
                algorithm_summary="当前所选文献范围内暂无已解析完成的文献，请调整文献筛选范围或等待解析完成。"
            ),
        )

    doc_ids = [d.id for d in docs]
    scoped_doc_id_set = {str(d.id) for d in docs}
    doc_year_map: dict[str, int | None] = {
        str(d.id): infer_document_year(d.year, d.title, d.source_filename) for d in docs
    }
    doc_sig = document_analysis_signature(docs)
    seed_terms, seed_embeddings, seed_sig = await load_authorized_kg_seeds(
        db,
        workspace_id,
        scoped_doc_ids=scoped_doc_id_set,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
        include_embeddings=True,
    )
    term_cache_key = (str(workspace_id), str(project_id or ""), doc_sig, seed_sig, top_n, min_freq)
    now_ts = time.monotonic()
    cached = _COOC_TERM_CACHE.get(term_cache_key)

    if cached and (now_ts - cached[0]) < _COOC_TERM_CACHE_TTL_SEC:
        chunk_count, all_chunk_ids_set, selected_terms, term_chunks_map = cached[1]
    else:
        raw_chunks = await load_lightweight_parent_chunks(db, doc_ids)
        chunk_records = [(cid, did, text) for cid, did, _, _, text in raw_chunks]
        chunk_count = len(chunk_records)
        all_chunk_ids_set = {cid for cid, _, _ in chunk_records}
        selected_terms, term_chunks_map = await asyncio.to_thread(
            _extract_candidate_terms_from_corpus,
            chunk_records,
            seed_terms,
            top_n,
            min_freq,
        )
        if len(_COOC_TERM_CACHE) >= 24:
            _COOC_TERM_CACHE.clear()
        _COOC_TERM_CACHE[term_cache_key] = (
            now_ts,
            (chunk_count, all_chunk_ids_set, selected_terms, term_chunks_map),
        )

    if not selected_terms:
        return CooccurrenceNetworkOut(
            nodes=[],
            edges=[],
            communities=[],
            meta=CooccurrenceMetaOut(
                total_docs=len(docs),
                total_chunks=chunk_count,
                algorithm_summary="当前筛选阈值下未命中足够高频学术主题，请降低最小频次阈值。",
            ),
        )

    def _compute_network_sync() -> CooccurrenceNetworkOut:
        chunk_to_terms: dict[str, list[str]] = defaultdict(list)
        for item in selected_terms:
            key = item["key"]
            for cid in term_chunks_map.get(key, set()):
                chunk_to_terms[cid].append(key)

        pair_co: Counter[tuple[str, str]] = Counter()
        for terms_in_chunk in chunk_to_terms.values():
            if len(terms_in_chunk) < 2:
                continue
            unique_sorted = sorted(set(terms_in_chunk))
            for u, v in itertools.combinations(unique_sorted, 2):
                pair_co[(u, v)] += 1

        node_ids = [item["key"] for item in selected_terms]
        node_labels = {item["key"]: item["term"] for item in selected_terms}
        bridge_pairs = find_bilingual_bridge_pairs(
            node_ids=node_ids,
            node_labels=node_labels,
            embeddings=seed_embeddings,
            cosine_threshold=0.76,
        )
        bridge_map: dict[tuple[str, str], float] = {}
        for u, v, w in bridge_pairs:
            pair = (u, v) if u < v else (v, u)
            bridge_map[pair] = w

        edges_out: list[CooccurrenceEdgeOut] = []
        nx_edges: list[tuple[str, str, float]] = []
        seen_pairs: set[tuple[str, str]] = set()

        for (u, v), co_count in pair_co.most_common():
            pair = (u, v) if u < v else (v, u)
            is_bridge = pair in bridge_map
            if co_count < min_cooccurrence and not is_bridge:
                continue
            cf_u = max(1, len(term_chunks_map.get(u, set())))
            cf_v = max(1, len(term_chunks_map.get(v, set())))
            salton = co_count / math.sqrt(cf_u * cf_v)
            jaccard = co_count / max(1, cf_u + cf_v - co_count)
            w = float(co_count) + (bridge_map[pair] if is_bridge else 0.0)
            edges_out.append(
                CooccurrenceEdgeOut(
                    source=u,
                    target=v,
                    co_count=int(co_count),
                    salton_cosine=round(salton, 4),
                    jaccard=round(jaccard, 4),
                    weight=round(w, 3),
                )
            )
            nx_edges.append((u, v, w))
            seen_pairs.add(pair)

        for (u, v), bw in bridge_map.items():
            if (u, v) in seen_pairs:
                continue
            edges_out.append(
                CooccurrenceEdgeOut(
                    source=u,
                    target=v,
                    co_count=0,
                    salton_cosine=round(min(0.99, bw / 3.0), 4),
                    jaccard=0.0,
                    weight=round(bw, 3),
                )
            )
            nx_edges.append((u, v, bw))

        node_types = {
            item["key"]: ("领域实体" if item["source"] == "kg_entity" else "统计主题")
            for item in selected_terms
        }
        node_weights = {item["key"]: float(item["frequency"]) for item in selected_terms}

        analytics = compute_network_analytics(
            node_ids=node_ids,
            node_labels=node_labels,
            node_types=node_types,
            node_weights=node_weights,
            edges=nx_edges,
            target_max_communities=7,
        )

        comm_members: dict[int, list[str]] = defaultdict(list)
        comm_chunks: dict[int, set[str]] = defaultdict(set)
        comm_doc_ids: dict[int, set[str]] = defaultdict(set)
        for item in selected_terms:
            key = item["key"]
            cid_num = analytics.node_metrics[key]["community_id"]
            comm_members[cid_num].append(key)
            comm_chunks[cid_num].update(term_chunks_map.get(key, set()))
            comm_doc_ids[cid_num].update(item["doc_ids"])

        weighted_sil, cluster_sils = compute_weighted_silhouette(comm_members, term_chunks_map)

        enriched_communities: list[KGCommunityOut] = []
        llr_label_by_comm: dict[int, str] = {}
        for comm in analytics.communities:
            llr_ranked = rank_cluster_llr_terms(
                cluster_unit_ids=comm_chunks.get(comm.id, set()),
                all_unit_ids=all_chunk_ids_set,
                term_units_map=term_chunks_map,
                term_labels=node_labels,
                candidate_keys=comm_members.get(comm.id, []),
                top_k=8,
            )
            top_llr_name = llr_ranked[0].term if llr_ranked else (comm.hub_entity or comm.label)
            llr_label = f"#{comm.id} {top_llr_name}"
            llr_label_by_comm[comm.id] = llr_label

            years = [
                y
                for did in comm_doc_ids.get(comm.id, set())
                if (y := doc_year_map.get(did)) is not None
            ]
            mean_year = round(sum(years) / len(years), 1) if years else None

            enriched_communities.append(
                KGCommunityOut(
                    id=comm.id,
                    label=comm.label,
                    size=comm.size,
                    hub_entity=comm.hub_entity,
                    dominant_type=comm.dominant_type,
                    top_entities=comm.top_entities,
                    silhouette=cluster_sils.get(comm.id, 0.0),
                    mean_year=mean_year,
                    llr_label=llr_label,
                    top_llr_terms=[
                        LLRTermOut(term=s.term, llr=s.llr, p_value=s.p_value) for s in llr_ranked
                    ],
                )
            )

        nodes_out: list[CooccurrenceNodeOut] = []
        for item in selected_terms:
            key = item["key"]
            m = analytics.node_metrics[key]
            nodes_out.append(
                CooccurrenceNodeOut(
                    id=key,
                    term=item["term"],
                    frequency=item["frequency"],
                    doc_frequency=item["doc_frequency"],
                    chunk_frequency=item["chunk_frequency"],
                    tfidf=item["tfidf"],
                    degree=m["degree"],
                    weighted_degree=m["weighted_degree"],
                    pagerank=m["pagerank"],
                    betweenness=m["betweenness"],
                    k_core=m["k_core"],
                    composite_score=m["composite_score"],
                    tier=m["tier"],
                    community_id=m["community_id"],
                    community_label=llr_label_by_comm.get(m["community_id"], m["community_label"]),
                    source=item["source"],
                    sample_doc_ids=item["doc_ids"][:10],
                )
            )

        algo_summary = (
            f"方法论：中英文学术停用词与地名/国标/行政机构噪声过滤 + C-Value 嵌套短语剪枝 (Frantzi et al., 2000) + TF-IDF 主题加权；"
            f"基于 {len(docs)} 篇文献 / {chunk_count} 个段落窗口构建精确共现矩阵（Salton 余弦 / Jaccard）并叠加中英文跨语言语义桥接；"
            f"采用自适应 Louvain 宏观社区聚类与 Dunning (1993) 对数似然率 (LLR) 聚类命名，"
            f"模块度 Q={analytics.modularity_q:.3f}，加权平均轮廓值 S={weighted_sil:.3f}（{analytics.community_count} 个聚类），"
            f"并结合加权度/PageRank/k-core 复合中心度执行 Core–Semicore–Semiperiphery–Periphery 四层核心—边缘划分。"
        )

        return CooccurrenceNetworkOut(
            nodes=nodes_out,
            edges=edges_out,
            communities=enriched_communities,
            meta=CooccurrenceMetaOut(
                node_count=len(nodes_out),
                edge_count=len(edges_out),
                total_docs=len(docs),
                total_chunks=chunk_count,
                community_count=analytics.community_count,
                modularity_q=analytics.modularity_q,
                weighted_silhouette=weighted_sil,
                density=analytics.density,
                avg_clustering=analytics.avg_clustering,
                tier_counts=analytics.tier_counts,
                algorithm_summary=algo_summary,
            ),
        )

    return await asyncio.to_thread(_compute_network_sync)
