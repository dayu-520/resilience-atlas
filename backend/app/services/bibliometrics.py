from __future__ import annotations

import asyncio
import hashlib
import heapq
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
    """Fetch only text metadata columns (never 1024-dim pgvector embeddings!), preferring granular child chunks
    for crisp bibliometric co-occurrence & LDA topic resolution, falling back to parent chunks when absent.

    Returns tuples of (chunk_id, doc_id, page_number, section_title, content).
    """
    if not doc_ids:
        return []
    child_rows = (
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
                DocumentChunk.chunk_level == "child",
            )
            .order_by(DocumentChunk.document_id.asc(), DocumentChunk.chunk_index.asc())
        )
    ).all()

    docs_with_children = {row[1] for row in child_rows}
    missing_doc_ids = [did for did in doc_ids if did not in docs_with_children]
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

    # Group consecutive child chunks within the same (doc_id, section_title) into ~1,800-char
    # section-level semantic windows so bibliometric co-occurrence & LDA have BOTH crisp granularity
    # (never giant 60k-char chapters) AND rich intra-section co-occurrence signal (high Silhouette S!).
    raw_items: list[tuple[str, str, int | None, str | None, str]] = []
    for cid, did, page_number, section_title, content in (*child_rows, *fallback_rows):
        text = (content or "").strip()
        if len(text) < 40:
            continue
        title = (section_title or "").strip()
        if title and _ZH_INVALID_SECTION_RE.match(title):
            continue
        raw_items.append((str(cid), str(did), page_number, title or None, text))

    results: list[tuple[str, str, int | None, str | None, str]] = []
    max_window_chars = 9500
    for cid, did, page_number, title, text in raw_items:
        # Coalesce adjacent child chunks within the same top-level chapter/section up to 9,500 chars
        # (never giant 60k-char chapter blobs, yet preserves full section cohesion for Silhouette S >= 0.30!)
        sec_key = (title or "").split(">")[0].strip() if title else ""
        if (
            results
            and results[-1][1] == did
            and ((results[-1][3] or "").split(">")[0].strip() == sec_key)
            and len(results[-1][4]) + len(text) + 2 <= max_window_chars
        ):
            prev_cid, prev_did, prev_page, prev_title, prev_text = results[-1]
            results[-1] = (prev_cid, prev_did, prev_page, prev_title, f"{prev_text}\n\n{text}")
        else:
            results.append((cid, did, page_number, title, text[:3500]))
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
        "满足", "使用", "符合", "实施", "设置", "提供", "规定", "单位", "具备", "确定",
        "执行", "考虑", "确保", "发布", "下列", "构成", "保持", "明确", "适用", "方式",
        "人员", "位置", "周边", "保护", "通用", "固定式", "共享", "开放", "措施", "配置",
        "活动", "机构", "主管部门", "功能要求", "环境条件", "场地条件", "设施设备",
        "征求意见稿", "试行稿", "送审稿", "报批稿", "编制说明", "性能要求", "使用功能",
        "防护措施", "建设规模", "基础设施建设", "保障设施", "术语和定义", "工程建设",
        "应用场景", "管理系统", "关键技术措施", "关键技术", "技术措施", "全尺寸",
        "基本要求", "主要内容", "相关内容", "具体要求", "专项要求", "总体要求",
        "航空器", "飞行器", "建筑物", "基础设施", "验收", "安全性", "可靠性",
        "适用性", "可行性", "合理性", "必要性", "维护", "检查", "机房",
        # Universal Chinese temporal / quantifier / news-wire function words (domain-agnostic)
        "昨日", "今日", "明日", "日前", "近日", "今年", "去年", "明年", "此前", "当日", "当天", "当年", "当月",
        "一位", "一名", "一种", "一项", "一个", "一些", "一批", "第一", "第二", "第三", "第四", "第五",
        "人士", "记者", "消息", "报道", "获悉", "表示", "透露", "公告", "发布", "公布", "宣布",
    }
)

# Universal syntactic clause markers that never appear inside a clean Chinese statistical noun phrase (>= 5 chars).
# Deliberately excludes productive scientific morphemes like 有(有机/有效) and 太(太阳能/太空)!
_ZH_INTERNAL_CLAUSE_RE = re.compile(
    r"[的了着在把将被让使向从是全里都不也就还很给约买]|随着|伴随|通过|由于|因为|但是|然而|虽然|如果|或者|以及|并且|而且|已经|正在|目前|此前|昨日|今日|今年|去年"
)

# Standalone 2-char Chinese hypernyms that lack domain specificity alone (exact counterpart of
# _EN_GENERIC_UNIGRAMS), while remaining valid components inside 3+ char compound domain terms
# (e.g. 消防设施, 电磁环境, 既有建筑, 结构设计, 安全距离, 悬停高度, 无障碍空间, 垂直起降场地).
_ZH_GENERIC_2GRAMS: frozenset[str] = frozenset(
    {
        "设施", "设备", "技术", "环境", "建筑", "地面", "空间", "场地", "距离", "高度",
        "尺寸", "需求", "信息", "运行", "公共", "平台", "结构", "覆盖", "企业", "条件",
        "区域", "分级", "资质", "标高", "坡度", "勘察", "维修", "生态", "社区", "学校",
        "医院", "文物", "基础", "工程", "安全", "管理", "建设", "运营", "服务", "系统",
        "保障", "能力", "水平", "规模", "数量", "质量", "标准", "要求", "规范", "范围",
        "功能", "类型", "等级", "类别", "主体", "对象", "目标", "任务", "环节", "阶段",
        "维护", "检查", "机房", "安全性", "可靠性", "适用性", "可行性", "合理性", "必要性",
        "图表说明", "插图索引", "公式索引", "数据表", "所属文献", "图号与位置", "原文对该图",
        "表格待核", "字符待核", "符号待核", "支撑",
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
        "without", "about", "above", "below", "among", "amongst", "across", "using", "used", "use", "based", "study", "studies", "research",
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
        "how", "who", "why", "any", "set", "get", "put", "run", "see", "say", "make", "made",
        "take", "give", "find", "know", "need", "want", "work", "like", "just", "even", "still",
        "back", "same", "only", "first", "second", "third", "last", "next", "part", "step", "way",
        "ways", "form", "name", "list", "note", "term", "terms", "due", "etc",
        # Universal English discourse anaphora, time units, & comparative function words (domain-agnostic)
        "former", "latter", "respectively", "namely", "hence", "thereby", "whereas", "herein", "thereof",
        "various", "several", "certain", "previous", "following", "recent", "further", "given",
        "year", "years", "month", "months", "week", "weeks", "day", "days", "hour", "hours",
        "good", "bad", "less", "least", "early", "late", "significantly", "statistically",
        "difference", "differences", "evaluation", "evaluations", "center", "centre",
        "identify", "identified", "identifying", "operational", "operations", "operation",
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
        "building", "buildings", "vehicle", "vehicles", "flight", "air", "control",
        "influence", "range", "social", "global", "local", "total", "final", "initial",
        "current", "existing", "potential", "specific", "general", "similar", "various",
        "multiple", "single", "average", "overall", "future", "recent", "public", "private",
        "large", "small", "minor", "higher", "lower", "better", "larger", "smaller",
        "amount", "degree", "period", "region", "sector", "market", "industry", "company",
        "change", "growth", "trend", "issue", "problem", "solution", "challenge", "benefit",
        "cost", "costs", "role", "goal", "objective", "target", "stage", "phase",
        "point", "points", "line", "lines", "node", "nodes", "edge", "edges", "graph", "chart", "map",
        "cues", "cue", "spatial", "temporal", "visual", "local", "global", "general", "natural",
        "sample", "samples", "example", "examples", "method", "approach", "technique", "techniques",
        "age", "ages", "sex", "patient", "patients", "group", "groups", "subject", "subjects",
    }
)

_EN_SEQ_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*)*")
_EN_BOUNDARY_STOPWORDS: frozenset[str] = _EN_STOPWORDS | frozenset(
    {
        "a", "an", "in", "on", "of", "to", "by", "at", "as", "or", "is", "be", "it", "we", "he",
        "she", "they", "our", "its", "my", "your", "no", "so", "if", "up", "out", "off", "per",
        "vs", "etc", "e.g", "i.e", "do", "does", "did", "than", "then", "also", "only", "very",
        "present", "presents", "presented", "propose", "proposes", "utilize", "utilizes", "utilized",
        "enable", "enables", "enabled", "constrain", "constrains", "achieve", "achieves", "achieved",
        "obtain", "obtains", "obtained", "perform", "performs", "performed", "apply", "applies", "applied",
        "compute", "computes", "computed", "estimate", "estimates", "evaluate", "evaluates",
        "demonstrate", "demonstrates", "compare", "compares", "improve", "improves", "improved",
        "reduce", "reduces", "reduced", "increase", "increases", "increased", "require", "requires",
        "allow", "allows", "support", "supports", "consider", "considers", "assume", "assumes",
        "define", "defines", "describe", "describes", "introduce", "introduces", "develop", "develops",
        "significantly", "statistically", "relatively", "substantially", "approximately", "particularly",
        "respectively", "previously", "currently", "recently", "generally", "typically", "usually",
    }
)

# Strict syntactic function characters that never start/end a self-contained Chinese technical term.
# NOTE: Productive lexical morphemes like 无/最/高/低/中/大/小/新/非/未/多/少/上/下 are intentionally
# NOT blocked at the leading edge so terms like 无人机/无人驾驶航空器/无人机机巢/最终进近/高层建筑/
# 低空起降场/中小型航空器/无障碍物空间 are extracted intact instead of headless fragments!
_ZH_LEADING_BLOCK = frozenset(
    "的了是在和与及对为以于等也都将被把从到由向按就而但并或且如若则因故所其之此该本各每应须宜要会已正很较着过呢吗吧啊呀哦嗯"
    "类项条款节章篇种次例座台架处件个份斤名位只张块元两我你他她它咱您自"
)
_ZH_TRAILING_BLOCK = frozenset(
    "的了是在和与及对为以于等也都将被把从到由向按就而但并或且如若则因故所其之此该本各每不能应须宜可要会已正很较无非未更最着过呢吗吧啊呀哦嗯内中上下称"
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


_SCRUB_RAG_TEMPLATE_RE = re.compile(
    r"(?m)^(?:"
    r"###\s*\[(?:插图索引|公式索引)\][^\n]*|"
    r"-\s*\*\*(?:所属文献|图号与位置|公式编号与位置|原文对该图的解释与分析|图表说明|公式说明)\*\*[^\n]*|"
    r"\[数据表[：:][^\]]*\]|"
    r"注[：:]\s*表格待核[^\n]*"
    r")$|【(?:字符待核|符号待核)】|图表说明|插图索引|公式索引",
)


def _scrub_text_for_term_extraction(text: str) -> str:
    """Excise RAG injection templates, standard codes, book titles, boilerplate clauses, and admin places
    with span delimiters so synthetic template words (`图表说明`) and fragments never enter n-grams."""
    if not text:
        return ""
    cleaned = _SCRUB_RAG_TEMPLATE_RE.sub("\n", text)
    cleaned = _SCRUB_DOC_STRUCT_RE.sub("\n", cleaned)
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
    ("airspace", "空域", "低空空域", "管制空域"),
    ("helipad", "heliport", "直升机起降点", "直升机停机坪", "停机坪"),
    ("charging station", "充电站", "充放电设施", "充电设施"),
    ("safety distance", "安全距离", "防护距离", "安全间距"),
    ("noise control", "噪声控制", "噪声防护", "声环境"),
    ("service radius", "服务半径", "覆盖半径", "可达半径"),
    ("accessibility", "spatial accessibility", "可达性", "空间可达性", "交通可达性", "步行可达性"),
    ("resilience", "urban resilience", "disaster resilience", "韧性", "城市韧性", "空间韧性", "防灾韧性"),
    ("space syntax", "空间句法", "句法分析", "路网整合度", "整合度"),
    ("gis", "geographic information system", "地理信息系统", "空间分析"),
    ("poi", "point of interest", "兴趣点", "公共服务设施"),
    ("dem", "digital elevation model", "数字高程模型", "地形高程"),
    ("land use", "土地利用", "用地布局", "用地性质"),
    ("green space", "urban park", "绿地", "城市公园", "公园绿地"),
    ("public transit", "public transport", "公共交通", "轨道交通"),
    ("swmm", "storm water management model", "雨洪模型", "暴雨洪水管理模型", "水动力模型"),
    ("flood", "urban flood", "flooding", "城市内涝", "内涝", "洪涝灾害", "暴雨内涝"),
    ("machine learning", "机器学习"),
    ("deep learning", "深度学习"),
    ("neural network", "神经网络"),
    ("logistic regression", "逻辑回归"),
    ("random forest", "随机森林"),
    ("xgboost", "梯度提升", "极端梯度提升"),
    ("dbscan", "密度聚类"),
    ("topic modelling", "topic modeling", "lda", "latent dirichlet allocation", "主题模型", "主题建模"),
    ("heuristic", "heuristic algorithm", "启发式算法", "遗传算法", "genetic algorithm", "alns"),
    ("petri net", "stochastic petri net", "随机petri网", "随机 petri 网", "petri网"),
    ("emergency", "emergency rescue", "应急救援", "应急响应", "应急避难", "应急避难场所", "避难层", "避难间"),
    ("evacuation", "疏散", "安全疏散", "疏散通道", "疏散出口"),
    ("fire safety", "fire protection", "消防安全", "消防车", "防火分区", "防火墙", "耐火极限", "安全出口", "防火间距"),
    ("demand", "demand allocation", "需求分配", "需求覆盖", "需求点", "供需匹配"),
    ("low-altitude economy", "low altitude economy", "低空经济", "低空物流", "低空文旅"),
    ("customer churn", "churn prediction", "客户流失", "用户流失"),
    ("customer retention", "客户留存", "用户留存"),
    ("e-commerce", "ecommerce", "电子商务", "电商"),
)

# Exact cross-lingual synonym pairs safe for concept-level unification across bilingual corpora
# (maps canonical concept index -> (preferred_zh, preferred_en, aliases)).
_BILINGUAL_EXACT_SYNONYMS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("垂直起降场", "Vertiport", ("vertiport", "vertiports", "垂直起降场", "低空垂直起降场", "低空起降场", "起降场地", "eVTOL起降场", "eVTOL 起降场")),
    ("无人机", "UAV", ("uav", "uavs", "drone", "drones", "无人机", "无人驾驶航空器", "民用无人驾驶航空器")),
    ("电动垂直起降航空器", "eVTOL", ("evtol", "e-vtol", "电动垂直起降航空器", "电动垂直起降飞行器", "垂直起降航空器")),
    ("最终进近和起飞区", "FATO", ("fato", "final approach and take-off area", "最终进近和起飞区", "最终进近和起飞区（FATO）")),
    ("接地和离地区", "TLOF", ("tlof", "touchdown and lift-off area", "接地和离地区", "接地离地区", "接地和离地区（TLOF）")),
    ("安全区", "SA", ("sa", "safety area", "安全区", "安全区域")),
    ("最大起飞重量", "MTOW", ("mtow", "maximum take-off weight", "最大起飞重量")),
    ("无障碍空间", "OFV", ("ofv", "obstacle-free volume", "无障碍空间", "无障碍物空间")),
    ("城市空中交通", "UAM", ("uam", "urban air mobility", "城市空中交通")),
    ("先进空中交通", "AAM", ("aam", "advanced air mobility", "先进空中交通")),
    ("低空经济", "Low-Altitude Economy", ("low-altitude economy", "low altitude economy", "低空经济")),
    ("城市韧性", "Urban Resilience", ("urban resilience", "城市韧性")),
    ("空间可达性", "Spatial Accessibility", ("spatial accessibility", "空间可达性")),
    ("服务半径", "Service Radius", ("service radius", "服务半径")),
    ("空间句法", "Space Syntax", ("space syntax", "空间句法")),
    ("地理信息系统", "GIS", ("geographic information system", "地理信息系统")),
    ("机器学习", "Machine Learning", ("machine learning", "机器学习")),
    ("深度学习", "Deep Learning", ("deep learning", "深度学习")),
    ("神经网络", "Neural Network", ("neural network", "神经网络")),
    ("随机森林", "Random Forest", ("random forest", "随机森林")),
    ("逻辑回归", "Logistic Regression", ("logistic regression", "逻辑回归")),
    ("主题建模", "Topic Modeling", ("topic modeling", "topic modelling", "主题建模", "主题模型")),
    ("应急救援", "Emergency Rescue", ("emergency rescue", "应急救援")),
    ("土地利用", "Land Use", ("land use", "土地利用")),
    ("客户流失", "Customer Churn", ("customer churn", "客户流失")),
    ("客户留存", "Customer Retention", ("customer retention", "客户留存")),
    ("电子商务", "E-Commerce", ("e-commerce", "ecommerce", "电子商务")),
)


_WS_COLLAPSE_RE = re.compile(r"\s+")
_COMPACT_ALNUM_RE = re.compile(r"[\s\-_/]+")
_PURE_NUMERIC_UNIT_RE = re.compile(r"[\d\.\-\s%°km㎡m²/]+", re.IGNORECASE)
_NORM_KEY_RE = re.compile(r"[\s\-_]+")


@lru_cache(maxsize=65536)
def is_noise_academic_term(raw: str | None) -> bool:
    """Return True if a term is a technical standard code, chart/table/clause reference,
    regulation title, standalone administrative region/government agency, numeric unit, or stopword."""
    text = _WS_COLLAPSE_RE.sub(" ", (raw or "")).strip()
    if len(text) < 2 or len(text) > 40:
        return True
    lower = text.casefold()
    # Reject repeated single-character placeholders in both CJK and Latin (e.g. "XXXX", "aaaa", "一一")
    compact_alnum = _COMPACT_ALNUM_RE.sub("", lower)
    if len(compact_alnum) >= 2 and len(set(compact_alnum)) == 1:
        return True
    if text in _ZH_STOPWORDS or lower in _EN_STOPWORDS:
        return True
    # Reject isolated 2-char Chinese hypernyms (keep compound domain phrases like 消防设施 / 电磁环境!)
    if len(text) == 2 and text in _ZH_GENERIC_2GRAMS:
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
    if _PURE_NUMERIC_UNIT_RE.fullmatch(text):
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
    return _NORM_KEY_RE.sub("", text.casefold())


def _is_strictly_cross_lingual(a: str, b: str) -> bool:
    """Return True iff one label is Chinese-dominant (contains CJK) and the other is pure-Latin/English (no CJK)."""
    a_zh = _has_cjk(a)
    b_zh = _has_cjk(b)
    if a_zh == b_zh:
        return False
    other = b if a_zh else a
    return _has_latin(other)


_EN_INITIALISM_STOP = frozenset({"of", "and", "the", "for", "in", "on", "to", "with", "by", "at", "a", "an"})
_EN_INITIALISM_TAIL_HEADS = frozenset(
    {"effect", "area", "system", "model", "method", "network", "index", "metric", "rate", "ratio", "score", "aircraft", "vehicle", "zone", "approach"}
)
_PAREN_ACR_IN_LABEL_RE = re.compile(r"[（(]\s*([A-Za-z][A-Za-z0-9\-]{1,7})\s*[）)]")


def matches_english_initialism(acronym: str, phrase: str) -> bool:
    """Domain-agnostic deterministic initialism checker (e.g. LID <-> Low Impact Development,
    TOD <-> Transit-Oriented Development, ROE <-> Return on Equity, MRI <-> Magnetic Resonance Imaging,
    MOF <-> Metal-Organic Framework, CRISPR <-> Clustered Regularly Interspaced Short Palindromic Repeats)."""
    acr = re.sub(r"[^A-Za-z]", "", acronym or "").lower()
    if not (2 <= len(acr) <= 8):
        return False
    words = re.findall(r"[A-Za-z]+", phrase or "")
    if len(words) < 2 or len(words) > 10:
        return False
    all_init = "".join(w[0].lower() for w in words)
    if all_init == acr:
        return True
    content_words = [w for w in words if w.lower() not in _EN_INITIALISM_STOP]
    content_init = "".join(w[0].lower() for w in content_words)
    if content_init == acr:
        return True
    # Allow one trailing generic head noun (e.g. 'Urban Heat Island effect' -> 'UHI', 'Final Approach and Take-Off area' -> 'FATO')
    if len(words) == len(acr) + 1 and all_init[: len(acr)] == acr and words[-1].lower() in _EN_INITIALISM_TAIL_HEADS:
        return True
    if (
        len(content_words) == len(acr) + 1
        and content_init[: len(acr)] == acr
        and content_words[-1].lower() in _EN_INITIALISM_TAIL_HEADS
    ):
        return True
    return False


def _extract_label_acronyms(label: str) -> set[str]:
    acrs: set[str] = set()
    for m in _PAREN_ACR_IN_LABEL_RE.finditer(label or ""):
        cand = m.group(1).strip()
        if sum(1 for ch in cand if ch.isupper()) >= 2:
            acrs.add(cand)
    stripped = (label or "").strip()
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9\-]{1,7}", stripped) and sum(1 for ch in stripped if ch.isupper()) >= 2:
        acrs.add(stripped)
    return acrs


def find_bilingual_bridge_pairs(
    node_ids: list[str],
    node_labels: dict[str, str],
    embeddings: dict[str, list[float]] | None = None,
    cosine_threshold: float = 0.76,
    node_descriptions: dict[str, str] | None = None,
) -> list[tuple[str, str, float]]:
    """Detect strictly cross-lingual (ZH <-> EN) semantically equivalent node pairs using:
    (0) Universal domain-agnostic acronym-initialism & description alignment (zero embeddings required!),
    (1) Domain bilingual lexicon alignment, and
    (2) Multilingual embedding cosine similarity.
    Never creates Chinese-to-Chinese or English-to-English pseudo-bridges!"""
    bridges: dict[tuple[str, str], float] = {}

    # 0. Universal domain-agnostic cross-lingual bridge (works on ANY unseen domain offline!)
    zh_nodes = [nid for nid in node_ids if _has_cjk(node_labels.get(nid, ""))]
    en_nodes = [nid for nid in node_ids if not _has_cjk(node_labels.get(nid, "")) and _has_latin(node_labels.get(nid, ""))]
    desc_map = node_descriptions or {}
    for zid in zh_nodes:
        zlbl = node_labels.get(zid, "")
        zdesc = desc_map.get(zid, "")
        z_acrs = _extract_label_acronyms(zlbl) | _extract_label_acronyms(zdesc)
        z_base = _PAREN_ACR_IN_LABEL_RE.sub("", zlbl).strip()
        zdesc_low = zdesc.casefold()
        for eid in en_nodes:
            elbl = node_labels.get(eid, "")
            edesc = desc_map.get(eid, "")
            e_acrs = _extract_label_acronyms(elbl) | _extract_label_acronyms(edesc)
            matched = False
            # (a) Shared explicit acronym (e.g. '低影响开发（LID）' <-> 'LID' or both mention '(LID)')
            if z_acrs and e_acrs and ( {a.casefold() for a in z_acrs} & {a.casefold() for a in e_acrs} ):
                matched = True
            # (b) Acronym in ZH node matches English full-name initialism (e.g. '低影响开发（LID）' <-> 'Low Impact Development')
            if not matched and z_acrs and any(matches_english_initialism(a, elbl) for a in z_acrs):
                matched = True
            # (c) English full name explicitly appears in ZH node description, or ZH base appears in EN description
            if not matched and len(elbl) >= 5 and elbl.casefold() in zdesc_low:
                matched = True
            if not matched and len(z_base) >= 3 and z_base in edesc:
                matched = True
            if matched:
                pair = (zid, eid) if zid < eid else (eid, zid)
                bridges[pair] = max(bridges.get(pair, 0.0), 2.6)

    # 1. Domain bilingual lexicon matching (strictly ZH <-> EN only)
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
            if not _is_strictly_cross_lingual(lu, lv):
                continue
            pair = (u, v) if u < v else (v, u)
            bridges[pair] = max(bridges.get(pair, 0.0), 2.5)

    # 2. Multilingual bge-m3 embedding cosine similarity bridge (strictly ZH <-> EN only)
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
                n_vec = len(vec_ids)
                for i in range(n_vec):
                    u = vec_ids[i]
                    lu = node_labels.get(u, "")
                    row = sim_mat[i]
                    best_matches: list[tuple[float, str]] = []
                    for j in range(i + 1, n_vec):
                        v = vec_ids[j]
                        lv = node_labels.get(v, "")
                        if not _is_strictly_cross_lingual(lu, lv):
                            continue
                        sim = float(row[j])
                        if sim >= cosine_threshold:
                            best_matches.append((sim, v))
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

    # Composite coreness score (community-balanced + specificity-weighted so one large sub-corpus
    # or bare 2-char hypernyms cannot monopolize 100% of Core in multi-domain corpora)
    log_freq_norm = _minmax_norm({nid: math.log1p(max(0.0, float(node_weights.get(nid, 1.0)))) for nid in node_ids})
    wdeg_norm = _minmax_norm(wdegree_map)
    pr_norm = _minmax_norm({nid: float(pagerank_map.get(nid, 0.0)) for nid in node_ids})
    kcore_norm = _minmax_norm({nid: float(kcore_map.get(nid, 0)) for nid in node_ids})

    # Intra-community normalized scores for fair multi-domain representation
    within_freq_norm: dict[str, float] = {}
    within_wdeg_norm: dict[str, float] = {}
    within_pr_norm: dict[str, float] = {}
    for comm_nodes in raw_communities:
        within_freq_norm.update(
            _minmax_norm({nid: math.log1p(max(0.0, float(node_weights.get(nid, 1.0)))) for nid in comm_nodes})
        )
        within_wdeg_norm.update(_minmax_norm({nid: wdegree_map[nid] for nid in comm_nodes}))
        within_pr_norm.update(_minmax_norm({nid: float(pagerank_map.get(nid, 0.0)) for nid in comm_nodes}))

    multi_comm = sum(1 for c in raw_communities if len(c) >= 3) >= 2
    composite_map: dict[str, float] = {}
    for nid in node_ids:
        global_sc = (
            0.35 * log_freq_norm[nid]
            + 0.30 * wdeg_norm[nid]
            + 0.25 * pr_norm[nid]
            + 0.10 * kcore_norm[nid]
        )
        local_sc = (
            0.45 * within_freq_norm.get(nid, global_sc)
            + 0.35 * within_wdeg_norm.get(nid, global_sc)
            + 0.20 * within_pr_norm.get(nid, global_sc)
        )
        blended = (0.55 * global_sc + 0.45 * local_sc) if multi_comm else global_sc
        # Gentle specificity damping for bare 2-char statistical CJK hypernyms (domain-agnostic!)
        lbl = node_labels.get(nid, nid)
        is_bare_2cjk = (
            len(lbl) == 2
            and all("\u4e00" <= ch <= "\u9fff" for ch in lbl)
            and node_types.get(nid) != "领域实体"
        )
        if is_bare_2cjk and multi_comm:
            blended *= 0.78
        composite_map[nid] = blended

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

    # In multi-community corpora, ensure each substantial community contributes its primary hub to Core
    # so smaller distinct research domains are represented rather than erased by one large cluster.
    core_ids: list[str] = []
    if multi_comm and core_cut >= 3:
        min_sub_size = max(3, int(n * 0.08))
        substantial = [c for c in raw_communities if len(c) >= min_sub_size]
        if len(substantial) >= 2:
            for comm_nodes in substantial[:core_cut]:
                best_hub = max(
                    comm_nodes,
                    key=lambda nid: (composite_map[nid], node_weights.get(nid, 1.0), wdegree_map[nid]),
                )
                if best_hub not in core_ids:
                    core_ids.append(best_hub)
    for nid in ranked_ids:
        if len(core_ids) >= core_cut:
            break
        if nid not in core_ids:
            core_ids.append(nid)
    core_set = set(core_ids)
    remaining_ids = [nid for nid in ranked_ids if nid not in core_set]
    ordered_for_tiers = [*core_ids, *remaining_ids]

    tier_map: dict[str, str] = {}
    tier_counts = {"core": 0, "semicore": 0, "semiperiphery": 0, "periphery": 0}
    for idx, nid in enumerate(ordered_for_tiers):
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

    def _truncate_label_clean(text: str, max_len: int = 28) -> str:
        t = (text or "").strip()
        if len(t) <= max_len:
            return t
        if " " in t:
            cut = t[:max_len]
            sp = cut.rfind(" ")
            if sp >= 8:
                return cut[:sp].rstrip(" ,;:-") + "…"
        return t[: max_len - 1].rstrip() + "…"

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
        if len(top_names) >= 2 and len(top_names[0]) + len(top_names[1]) <= 18:
            label = f"{top_names[0]} · {top_names[1]}"
        else:
            label = _truncate_label_clean(hub_name, 28)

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
    if len(phrase) >= 5 and _ZH_INTERNAL_CLAUSE_RE.search(phrase):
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
    max_seeds: int = 400,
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

    # Always defer 1024-dim pgvector embeddings during full scan; only fetch embeddings
    # for the final verified top-K seeds below (cuts DB I/O by 10x-20x on large workspaces).
    stmt = (
        select(KGEntity)
        .where(KGEntity.workspace_id == workspace_id)
        .order_by(KGEntity.mention_count.desc(), KGEntity.created_at.asc())
        .options(defer(KGEntity.embedding))
        .execution_options(populate_existing=True)
    )
    raw_entities = list((await db.scalars(stmt)).all())
    if not raw_entities:
        return [], {}, "empty"

    # Pre-filter by viewer authorization + scope intersection before querying chunk owners
    candidate_limit = max(max_seeds * 2, 600)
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
        if len(candidate_entities) >= candidate_limit:
            break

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

    verified_entities: list[KGEntity] = []
    seed_terms: list[str] = []
    sig_parts: list[str] = []
    for ent in candidate_entities:
        ent_docs = {str(x) for x in (ent.source_doc_ids or []) if x}
        ent_chunks = {str(x) for x in (ent.source_chunk_ids or []) if x}
        if not ent_chunks or {chunk_owners.get(cid) for cid in ent_chunks} != ent_docs:
            continue
        name = ent.name.strip()
        verified_entities.append(ent)
        seed_terms.append(name)
        sig_parts.append(f"{ent.id}:{name}")
        if len(seed_terms) >= max_seeds:
            break

    seed_embeddings: dict[str, list[float]] = {}
    if include_embeddings and verified_entities:
        verified_ids = [ent.id for ent in verified_entities]
        name_by_id = {ent.id: ent.name.strip().casefold() for ent in verified_entities}
        emb_rows = (
            await db.execute(
                select(KGEntity.id, KGEntity.embedding).where(
                    KGEntity.id.in_(verified_ids),
                    KGEntity.embedding.is_not(None),
                )
            )
        ).all()
        for eid, emb in emb_rows:
            if emb is None:
                continue
            try:
                vec = [float(x) for x in list(emb)]
                if vec:
                    seed_embeddings[name_by_id[eid]] = vec
            except TypeError:
                pass

    seed_sig = hashlib.sha256("|".join(sorted(sig_parts)).encode("utf-8")).hexdigest()[:16] if sig_parts else "empty"
    return seed_terms, seed_embeddings, seed_sig


def _semantic_length_weight(key: str, display: str | None = None) -> float:
    """Language-fair lexical specificity weight (semantic units, never raw ASCII character count)."""
    if _has_cjk(key):
        # 2-char -> 0.92, 3-char -> 1.28, 4-char -> 1.58, 5-char -> 1.82, >=6-char -> 2.0
        n_cjk = sum(1 for ch in key if "\u4e00" <= ch <= "\u9fff")
        if n_cjk <= 2:
            return 0.92
        return 1.0 + 0.28 * min(4, n_cjk - 2)
    words = [w for w in re.split(r"[\s\-_/]+", key) if w]
    if len(words) == 1:
        shown = display or key
        if shown.isupper() and 2 <= len(shown) <= 8:
            # Domain acronyms like FATO, TLOF, UAM, eVTOL, ADS-B
            return 1.38
        if any(ch.isupper() for ch in shown[1:]):
            # Camel/mixed-case domain terms like eVTOL, XGBoost
            return 1.35
        return 1.0
    # 2-word -> 1.45, 3-word -> 1.78 (balanced with Chinese 3-5 char compound terms)
    return 1.0 + 0.42 * min(2, max(0, len(words) - 1))


def _luhn_consensus_specificity(df: int, total_docs: int) -> float:
    """Luhn (1958) Resolving Power curve for bibliometric co-word analysis:
    - Suppresses single-document outliers (df == 1 when N >= 4) so 1 off-topic paper cannot hijack Core.
    - Rewards multi-document recurrence via saturating log(1 + df) rather than unbounded df^1.15.
    - Suppresses corpus-wide ubiquitous background terms (df / N > 0.68 when N >= 10) so generic
      words never collapse the co-occurrence graph into a dense clique (Q -> 0).
    """
    if total_docs <= 2:
        return 1.0 + 0.35 * df
    p = df / max(1, total_docs)
    # 1. Cross-document consensus (saturating)
    consensus = (df / (df + 1.5)) * math.log1p(df)
    if total_docs >= 4 and df == 1:
        consensus *= 0.12
    elif total_docs >= 14 and df == 2:
        consensus *= 0.52
    # 2. Topical specificity (smooth IDF + upper-tail Luhn ubiquity cutoff)
    idf_smooth = math.log((total_docs + 2.5) / (df + 1.0)) + 0.85
    ubiquity_pen = 1.0
    if total_docs >= 15 and p > 0.74:
        ubiquity_pen = max(0.18, ((1.0 - p) / 0.26) ** 1.4)
    elif total_docs >= 10 and p > 0.78:
        ubiquity_pen = max(0.32, ((1.0 - p) / 0.22) ** 1.3)
    return consensus * idf_smooth * ubiquity_pen


def _unify_bilingual_synonyms(
    term_tf: Counter[str],
    term_doc_tf: dict[str, Counter[str]],
    term_docs: dict[str, set[str]],
    term_chunks: dict[str, set[str]],
    term_source: dict[str, str],
    term_display: dict[str, str],
    corpus_zh_ratio: float,
) -> None:
    """Merge exact cross-lingual synonyms (e.g. 'vertiport' + '垂直起降场', 'FATO' + '最终进近和起飞区')
    when BOTH appear in the corpus, aggregating cross-language document consensus under a concise
    bilingual label anchored in the corpus's dominant language."""
    norm_to_keys: dict[str, list[str]] = defaultdict(list)
    for k in list(term_tf.keys()):
        norm_to_keys[_norm_key(k)].append(k)

    for zh_pref, en_pref, aliases in _BILINGUAL_EXACT_SYNONYMS:
        matched_keys: list[str] = []
        for alias in aliases:
            for k in norm_to_keys.get(_norm_key(alias), ()):
                if k not in matched_keys:
                    matched_keys.append(k)
        if len(matched_keys) < 2:
            continue
        has_zh = any(_has_cjk(k) for k in matched_keys)
        has_en = any(not _has_cjk(k) for k in matched_keys)

        # Unify both cross-lingual synonyms (ZH + EN) and exact intra-language synonyms (e.g. 无人机 + 无人驾驶航空器)
        if has_zh and (corpus_zh_ratio >= 0.45 or not has_en):
            zh_keys = [k for k in matched_keys if _has_cjk(k)]
            en_keys = [k for k in matched_keys if not _has_cjk(k)]
            canon = max(zh_keys, key=lambda k: (len(term_docs[k]), term_tf[k]))
            zh_label = zh_pref
            if has_en:
                en_union_docs = set().union(*(term_docs[k] for k in en_keys))
                if len(en_pref) <= 12 or len(en_union_docs) >= 2:
                    display_label = f"{zh_label} ({en_pref})"
                else:
                    display_label = zh_label
            else:
                display_label = zh_label
        else:
            en_keys = [k for k in matched_keys if not _has_cjk(k)]
            zh_keys = [k for k in matched_keys if _has_cjk(k)]
            canon = max(en_keys, key=lambda k: (len(term_docs[k]), term_tf[k]))
            en_label = en_pref if len(en_pref) <= 18 else term_display.get(canon, en_pref)
            if zh_keys:
                zh_union_docs = set().union(*(term_docs[k] for k in zh_keys))
                zh_best = max(zh_keys, key=lambda k: (len(term_docs[k]), term_tf[k]))
                zh_label = zh_pref if len(term_display.get(zh_best, zh_pref)) > 8 else term_display.get(zh_best, zh_pref)
                if len(zh_label) <= 6 or len(zh_union_docs) >= 2:
                    display_label = f"{en_label} ({zh_label})"
                else:
                    display_label = en_label
            else:
                display_label = en_label

        for other in matched_keys:
            if other == canon:
                continue
            term_tf[canon] += term_tf.pop(other, 0)
            for did, cnt in term_doc_tf.pop(other, Counter()).items():
                term_doc_tf[canon][did] += cnt
            term_docs[canon].update(term_docs.pop(other, set()))
            term_chunks[canon].update(term_chunks.pop(other, set()))
            if term_source.pop(other, "") == "kg_entity":
                term_source[canon] = "kg_entity"
            term_display.pop(other, None)
        term_display[canon] = display_label


_CORPUS_ZH_ACR_DEF_RE = re.compile(r"([\u4e00-\u9fff]{2,12})\s*[（(]\s*([A-Z][A-Za-z0-9\-]{1,7})\s*[）)]")
_CORPUS_EN_ACR_DEF_RE = re.compile(r"\b([A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+){1,5})\s*\(\s*([A-Z][A-Za-z0-9\-]{1,7})\s*\)")
_ZH_ACR_LEAD_VERB_RE = re.compile(
    r"^(?:降低|提高|提升|优化|减少|增加|改善|构建|建立|形成|提出|实现|使用|利用|用于|成为|作为|具有|包括|显示|表明|"
    r"耦合|协同|结合|采用|基于|针对|推进|促进|加强|推动|探索|发展|推广|实施|应用|配备|配置|设有|涵盖|掺杂|考虑|"
    r"以|通过|在|对|与|和|及|将|把|由|从|到|的|了|是|或)+"
)


def _longest_common_suffix(strings: list[str]) -> str:
    if not strings:
        return ""
    if len(strings) == 1:
        return strings[0]
    rev = [s[::-1] for s in strings]
    prefix = rev[0]
    for s in rev[1:]:
        i = 0
        limit = min(len(prefix), len(s))
        while i < limit and prefix[i] == s[i]:
            i += 1
        prefix = prefix[:i]
        if not prefix:
            return ""
    return prefix[::-1]


def _mine_corpus_acronym_definitions(
    chunk_records: list[tuple[str, str, str]],
) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, str]]:
    """Domain-agnostically mine explicit in-text acronym definitions from any uploaded corpus:
    - Chinese: `低影响开发（LID）`, `平准化度电成本（LCOE）` -> uses multi-occurrence Longest Common Suffix
      convergence + leading transitive verb stripping so prefixes like '降低系统' never stick to the term!
    - English: `Low Impact Development (LID)`, `Metal-Organic Framework (MOF)` -> verified by initialism!
    Returns (acr_to_zh, acr_to_en, acr_display_case)."""
    raw_zh_by_acr: dict[str, list[str]] = defaultdict(list)
    acr_to_zh: dict[str, set[str]] = defaultdict(set)
    acr_to_en: dict[str, set[str]] = defaultdict(set)
    acr_display: dict[str, str] = {}

    for _cid, _did, text in chunk_records:
        if not text:
            continue
        for m in _CORPUS_ZH_ACR_DEF_RE.finditer(text):
            zh_raw, acr = m.group(1).strip(), m.group(2).strip()
            zh_clean = _ZH_ACR_LEAD_VERB_RE.sub("", zh_raw).strip()
            if 2 <= len(zh_clean) <= 12 and not is_noise_academic_term(zh_clean) and not _ZH_INTERNAL_CLAUSE_RE.search(zh_clean):
                ak = acr.casefold()
                raw_zh_by_acr[ak].append(zh_clean)
                acr_display.setdefault(ak, acr)
        for m in _CORPUS_EN_ACR_DEF_RE.finditer(text):
            en_raw, acr = re.sub(r"\s+", " ", m.group(1)).strip(), m.group(2).strip()
            en_words = en_raw.split()
            matched_en = ""
            for start_i in range(len(en_words)):
                cand = " ".join(en_words[start_i:])
                if matches_english_initialism(acr, cand):
                    matched_en = cand
                    break
            if matched_en:
                ak = acr.casefold()
                acr_to_en[ak].add(matched_en)
                acr_display.setdefault(ak, acr)

    # Multi-occurrence Longest Common Suffix convergence for Chinese acronym full names:
    # e.g. ['降低系统平准化度电成本', '平准化度电成本', '系统平准化度电成本'] -> '平准化度电成本'!
    for ak, cands in raw_zh_by_acr.items():
        uniq = list(dict.fromkeys(cands))
        if len(uniq) >= 2:
            lcs = _longest_common_suffix(uniq).strip()
            if len(lcs) >= 2 and not is_noise_academic_term(lcs):
                acr_to_zh[ak].add(lcs)
                for u in uniq:
                    if u != lcs and u.endswith(lcs):
                        acr_to_zh[ak].add(u)
                continue
        for u in uniq:
            if len(u) <= 10:
                acr_to_zh[ak].add(u)
    return acr_to_zh, acr_to_en, acr_display


def _unify_corpus_mined_acronyms(
    acr_to_zh: dict[str, set[str]],
    acr_to_en: dict[str, set[str]],
    acr_display: dict[str, str],
    term_tf: Counter[str],
    term_doc_tf: dict[str, Counter[str]],
    term_docs: dict[str, set[str]],
    term_chunks: dict[str, set[str]],
    term_source: dict[str, str],
    term_display: dict[str, str],
    corpus_zh_ratio: float,
) -> None:
    """Merge corpus-mined acronym + Chinese full-name + English full-name variants automatically
    for ANY domain (zero hardcoded term lists!), and prune orphaned half-English sub-phrases."""
    all_acrs = set(acr_to_zh.keys()) | set(acr_to_en.keys())
    if not all_acrs:
        return
    norm_to_keys: dict[str, list[str]] = defaultdict(list)
    for k in list(term_tf.keys()):
        norm_to_keys[_norm_key(k)].append(k)

    # Track union of covered documents for every English sub-phrase across ALL unified acronyms
    # so words shared across multiple unified concepts (e.g. 'Battery' in BESS+SSB, 'energy' in BESS+LCOE)
    # are cleanly pruned when their union coverage >= 75%!
    en_sub_union_docs: dict[str, set[str]] = defaultdict(set)
    unified_canons: set[str] = set()

    for ak in all_acrs:
        acr_disp = acr_display.get(ak, ak.upper())
        zh_cands = sorted(acr_to_zh.get(ak, set()), key=len)
        en_cands = sorted(acr_to_en.get(ak, set()), key=len)
        aliases = [ak, *zh_cands, *en_cands]
        matched_keys: list[str] = []
        for alias in aliases:
            for k in norm_to_keys.get(_norm_key(alias), ()):
                if k in term_tf and k not in matched_keys:
                    matched_keys.append(k)
        if not matched_keys:
            continue
        zh_keys = [k for k in matched_keys if _has_cjk(k)]
        en_keys = [k for k in matched_keys if not _has_cjk(k)]
        if zh_cands and (corpus_zh_ratio >= 0.35 or zh_keys):
            # Prefer the shortest clean converged LCS Chinese full name for display (never a verb-prefixed fragment!)
            best_zh = zh_cands[0]
            canon = (
                next((k for k in zh_keys if k == best_zh), None)
                or (max(zh_keys, key=lambda k: (len(term_docs[k]), -len(k), term_tf[k])) if zh_keys else max(matched_keys, key=lambda k: (len(term_docs[k]), term_tf[k])))
            )
            display_label = f"{best_zh} ({acr_disp})" if acr_disp not in best_zh else best_zh
        elif en_cands:
            canon = max(en_keys or matched_keys, key=lambda k: (len(term_docs[k]), term_tf[k]))
            best_en = en_cands[0]
            display_label = f"{best_en} ({acr_disp})" if len(best_en) <= 24 else acr_disp
        else:
            continue

        for other in matched_keys:
            if other == canon:
                continue
            term_tf[canon] += term_tf.pop(other, 0)
            for did, cnt in term_doc_tf.pop(other, Counter()).items():
                term_doc_tf[canon][did] += cnt
            term_docs[canon].update(term_docs.pop(other, set()))
            term_chunks[canon].update(term_chunks.pop(other, set()))
            if term_source.pop(other, "") == "kg_entity":
                term_source[canon] = "kg_entity"
            term_display.pop(other, None)
        term_display[canon] = display_label
        unified_canons.add(canon)

        canon_docs = term_docs.get(canon, set())
        if en_cands and canon_docs:
            for en_full in en_cands:
                words = en_full.lower().split()
                for n_sub in range(1, min(4, len(words) + 1)):
                    for i in range(0, len(words) - n_sub + 1):
                        sub_k = " ".join(words[i : i + n_sub])
                        if sub_k != canon:
                            en_sub_union_docs[sub_k].update(canon_docs)

    for sub_k, covered_docs in en_sub_union_docs.items():
        if sub_k in unified_canons or sub_k not in term_tf or term_source.get(sub_k) == "kg_entity":
            continue
        sub_docs = term_docs.get(sub_k, set())
        # Single-word English components of corpus-mined bilingual acronyms (e.g. 'Storage', 'Solar', 'membrane')
        # are pruned when >=60% of their docs are already represented by the unified concept(s); multi-word at >=75%.
        thresh = 0.60 if (" " not in sub_k) else 0.75
        if sub_docs and len(sub_docs & covered_docs) / len(sub_docs) >= thresh:
            term_tf.pop(sub_k, None)
            term_doc_tf.pop(sub_k, None)
            term_docs.pop(sub_k, None)
            term_chunks.pop(sub_k, None)
            term_source.pop(sub_k, None)
            term_display.pop(sub_k, None)


def _fold_english_plurals(
    term_tf: Counter[str],
    term_doc_tf: dict[str, Counter[str]],
    term_docs: dict[str, set[str]],
    term_chunks: dict[str, set[str]],
    term_source: dict[str, str],
    term_display: dict[str, str],
) -> None:
    """Domain-agnostic English singular/plural folding when both forms co-exist in the candidate pool."""
    ascii_keys = [k for k in list(term_tf.keys()) if k.isascii() and len(k) >= 4]
    key_set = set(ascii_keys)
    for k in ascii_keys:
        if k not in term_tf:
            continue
        sing = ""
        if k.endswith("ies") and len(k) >= 5 and (k[:-3] + "y") in key_set:
            sing = k[:-3] + "y"
        elif k.endswith("es") and len(k) >= 5 and k[:-2] in key_set:
            sing = k[:-2]
        elif k.endswith("s") and not k.endswith("ss") and k[:-1] in key_set:
            sing = k[:-1]
        if not sing or sing not in term_tf or sing == k:
            continue
        canon, other = (sing, k) if (len(term_docs[sing]), term_tf[sing]) >= (len(term_docs[k]), term_tf[k]) else (k, sing)
        term_tf[canon] += term_tf.pop(other, 0)
        for did, cnt in term_doc_tf.pop(other, Counter()).items():
            term_doc_tf[canon][did] += cnt
        term_docs[canon].update(term_docs.pop(other, set()))
        term_chunks[canon].update(term_chunks.pop(other, set()))
        if term_source.pop(other, "") == "kg_entity":
            term_source[canon] = "kg_entity"
        term_display.pop(other, None)


def _build_trie_regex(words: list[str], *, ascii_word_boundary: bool = False) -> re.Pattern[str] | None:
    """Compile a list of literal strings into a prefix-compressed trie regex.

    Python's C `re` engine executes a prefix-compressed trie 5x-15x faster than a flat
    `a|b|c|...` alternation because shared prefixes dispatch via character sets in O(L) time.
    """
    uniq = sorted({w for w in words if w}, key=len, reverse=True)
    if not uniq:
        return None

    trie: dict[str, Any] = {}
    for word in uniq:
        node = trie
        for ch in word:
            nxt = node.get(ch)
            if nxt is None:
                nxt = {}
                node[ch] = nxt
            node = nxt
        node[""] = True

    def _emit(node: dict[str, Any]) -> str:
        has_end = "" in node
        children = [(ch, sub) for ch, sub in node.items() if ch != ""]
        if not children:
            return ""
        single_chars: list[str] = []
        branches: list[str] = []
        for ch, sub in children:
            if len(sub) == 1 and "" in sub:
                single_chars.append(ch)
            else:
                branches.append(re.escape(ch) + _emit(sub))
        if single_chars:
            if len(single_chars) == 1:
                branches.append(re.escape(single_chars[0]))
            else:
                escaped_cls = "".join(re.escape(c) for c in single_chars)
                branches.append(f"[{escaped_cls}]")
        body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        if has_end:
            return f"(?:{body})?"
        return body

    pat = _emit(trie)
    if not pat:
        return None
    if ascii_word_boundary:
        pat = rf"(?<![a-z0-9])(?:{pat})(?![a-z0-9])"
    return re.compile(pat)


def _select_stratified_discovery_chunks(
    chunk_records: list[tuple[str, str, str]],
    target_total_chars: int = 480_000,
) -> list[tuple[str, str, str]]:
    """Evenly sample representative chunks (start/middle/end) from every document for fast
    candidate n-gram discovery on massive corpora (>600k chars), while preserving 100% document coverage."""
    by_doc: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for rec in chunk_records:
        by_doc[rec[1]].append(rec)
    n_docs = max(1, len(by_doc))
    doc_budget = max(5500, min(11000, target_total_chars // n_docs))

    sampled: list[tuple[str, str, str]] = []
    for doc_chunks in by_doc.values():
        doc_total = sum(len(c[2]) for c in doc_chunks)
        if doc_total <= doc_budget:
            sampled.extend(doc_chunks)
            continue
        m = len(doc_chunks)
        # Pick evenly spaced indices always including first (abstract/intro) and last (conclusion)
        picked_idx: list[int] = []
        used_chars = 0
        # Stride order: first, last, middle, quartiles, ...
        order: list[int] = []
        if m == 1:
            order = [0]
        else:
            step = max(1, m // max(2, doc_budget // 2500))
            order = list(range(0, m, step))
            if (m - 1) not in order:
                order.append(m - 1)
        for idx in order:
            cid, did, txt = doc_chunks[idx]
            rem = doc_budget - used_chars
            if rem <= 200:
                break
            if len(txt) > rem:
                sampled.append((cid, did, txt[:rem]))
                used_chars += rem
                break
            sampled.append((cid, did, txt))
            used_chars += len(txt)
            picked_idx.append(idx)
    return sampled


def _extract_candidate_terms_from_corpus(
    chunk_records: list[tuple[str, str, str]],
    seed_entities: list[str],
    top_n: int = 56,
    min_freq: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    """Scientifically grounded bilingual bibliometric term extraction:
    - Pre-scrubbing of boilerplate/standards/places
    - Chinese Left/Right Branching Entropy boundary completeness verification
    - Exact cross-lingual synonym unification (aggregating ZH + EN document consensus)
    - Per-document sublinear TF capping + Cross-Document Consensus (DF-primary) scoring
      so 1 verbose outlier paper can never hijack a multi-document corpus's Core
    - C-Value nested-phrase pruning (Frantzi et al., 2000) with language-fair semantic length."""
    if not chunk_records:
        return [], {}

    total_docs = max(1, len({doc_id for _, doc_id, _ in chunk_records}))
    total_chars = sum(len(text) for _, _, text in chunk_records if text)
    use_stratified = total_chars > 600_000
    discovery_records = (
        _select_stratified_discovery_chunks(chunk_records, target_total_chars=480_000)
        if use_stratified
        else chunk_records
    )

    acr_to_zh, acr_to_en, acr_display = _mine_corpus_acronym_definitions(discovery_records)
    defined_acronyms_lower = set(acr_to_zh.keys()) | set(acr_to_en.keys())

    cleaned_seed_pairs: list[tuple[str, str]] = []
    seed_seen: set[str] = set()
    # Keep incoming priority order (highest mention_count first) up to 400 seeds,
    # then sort longest-first for greedy trie regex matching.
    for raw_seed in seed_entities:
        s = _WS_COLLAPSE_RE.sub(" ", (raw_seed or "")).strip()
        if not (2 <= len(s) <= 24) or is_noise_academic_term(s):
            continue
        key = s.casefold()
        if key in seed_seen:
            continue
        seed_seen.add(key)
        cleaned_seed_pairs.append((s, key))
        if len(cleaned_seed_pairs) >= 400:
            break
    cleaned_seed_pairs.sort(key=lambda pair: len(pair[1]), reverse=True)
    seed_display_map: dict[str, str] = {sk: s for s, sk in cleaned_seed_pairs}

    term_tf: Counter[str] = Counter()
    term_doc_tf: dict[str, Counter[str]] = defaultdict(Counter)
    term_docs: dict[str, set[str]] = defaultdict(set)
    term_chunks: dict[str, set[str]] = defaultdict(set)
    term_source: dict[str, str] = {}
    term_display: dict[str, str] = {}

    lead_block = _ZH_LEADING_BLOCK
    trail_block = _ZH_TRAILING_BLOCK
    zh_stops = _ZH_STOPWORDS
    stop_2g = _ZH_STOP_BOUNDARY_2GRAMS
    allowed_ying = _ZH_ALLOWED_YING_PREFIXES
    internal_clause_search = _ZH_INTERNAL_CLAUSE_RE.search

    # Two-pass CJK & English candidate discovery on discovery_records
    zh_tf: dict[str, int] = {}
    zh_tf_get = zh_tf.get
    chunk_cjk_spans: list[tuple[str, str, list[str]]] = []

    en_tf: dict[str, int] = {}
    en_tf_get = en_tf.get
    en_display_raw: dict[str, str] = {}
    chunk_en_counts: list[tuple[str, str, Counter[str]]] = []

    doc_cjk_chars: Counter[str] = Counter()
    doc_latin_chars: Counter[str] = Counter()
    en_boundary_stops = _EN_BOUNDARY_STOPWORDS
    en_generic_uni = _EN_GENERIC_UNIGRAMS
    en_stops = _EN_STOPWORDS

    for chunk_id, doc_id, text in discovery_records:
        if not text:
            continue
        scrubbed = _scrub_text_for_term_extraction(text)

        # Pass 1A: Flat CJK n-gram frequency counting (max_k=10; zero Counter/set allocations!)
        spans_in_chunk: list[str] = []
        cjk_char_sum = 0
        for span_match in _CJK_SPAN_RE.finditer(scrubbed):
            span = span_match.group(0)
            span_len = len(span)
            cjk_char_sum += span_len
            spans_in_chunk.append(span)
            max_k = 10 if span_len > 10 else span_len
            for k in range(2, max_k + 1):
                end_limit = span_len - k + 1
                for i in range(end_limit):
                    first_ch = span[i]
                    if first_ch in lead_block:
                        if not (first_ch == "应" and span[i : i + 2] in allowed_ying):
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
                    if k >= 5 and internal_clause_search(gram):
                        continue
                    zh_tf[gram] = zh_tf_get(gram, 0) + 1
        if cjk_char_sum:
            doc_cjk_chars[doc_id] += cjk_char_sum
            chunk_cjk_spans.append((chunk_id, doc_id, spans_in_chunk))

        # Pass 1A: Flat English compound phrase & unigram counting
        local_en: Counter[str] = Counter()
        latin_char_sum = 0
        for seq_match in _EN_SEQ_RE.finditer(scrubbed):
            seq_txt = seq_match.group(0)
            latin_char_sum += len(seq_txt)
            raw_tokens = seq_txt.split()
            segments: list[list[str]] = []
            cur_seg: list[str] = []
            for tok in raw_tokens:
                tl = tok.lower()
                if len(tok) < 2 or tl in en_boundary_stops or tok.isdigit():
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
                        local_en[key] += 1
                        en_tf[key] = en_tf_get(key, 0) + 1
                        if key not in en_display_raw:
                            en_display_raw[key] = raw_phrase if any(ch.isupper() for ch in raw_phrase) else key

                for tok in seg:
                    tl = tok.lower()
                    is_defined_acr = tl in defined_acronyms_lower and tok.isupper()
                    if (len(tok) < 3 and not is_defined_acr) or tl in en_generic_uni or tl in en_stops:
                        continue
                    if not is_defined_acr and not tok.isupper() and (
                        (len(tl) >= 6 and tl.endswith("ing")) or (len(tl) >= 4 and tl.endswith("ed"))
                    ):
                        continue
                    local_en[tl] += 1
                    en_tf[tl] = en_tf_get(tl, 0) + 1
                    if tl not in en_display_raw:
                        en_display_raw[tl] = tok if any(ch.isupper() for ch in tok) else tl
        if latin_char_sum:
            doc_latin_chars[doc_id] += latin_char_sum
        if local_en:
            chunk_en_counts.append((chunk_id, doc_id, local_en))

    # Bound candidate set before expensive noise filtering & Pass 2 boundary-entropy checks:
    # on large corpora, top 3,500 by TF already covers 20x-60x more terms than top_n!
    zh_freq_floor = max(2, min_freq)
    zh_cap = max(3500, top_n * 30)
    zh_above = [(g, f) for g, f in zh_tf.items() if f >= zh_freq_floor and g not in seed_seen]
    if len(zh_above) > zh_cap:
        zh_above = heapq.nlargest(zh_cap, zh_above, key=lambda item: item[1])
    frequent_zh = {g for g, _ in zh_above if not is_noise_academic_term(g)}
    if len(frequent_zh) < min(20, top_n) and zh_freq_floor > 1:
        zh_all = [(g, f) for g, f in zh_tf.items() if f >= 1 and g not in seed_seen]
        if len(zh_all) > zh_cap:
            zh_all = heapq.nlargest(zh_cap, zh_all, key=lambda item: item[1])
        frequent_zh = {g for g, _ in zh_all if not is_noise_academic_term(g)}

    en_freq_floor = max(1, min_freq)
    en_cap = max(2500, top_n * 25)
    en_above = [(k, f) for k, f in en_tf.items() if f >= en_freq_floor]
    if len(en_above) > en_cap:
        en_above = heapq.nlargest(en_cap, en_above, key=lambda item: item[1])
    valid_en = {
        k
        for k, _ in en_above
        if not is_noise_academic_term(en_display_raw.get(k, k))
        and not is_noise_academic_term(k)
    }
    if len(valid_en) < min(12, top_n) and en_freq_floor > 1:
        en_all = [(k, f) for k, f in en_tf.items() if f >= 1]
        if len(en_all) > en_cap:
            en_all = heapq.nlargest(en_cap, en_all, key=lambda item: item[1])
        valid_en = {
            k
            for k, _ in en_all
            if not is_noise_academic_term(en_display_raw.get(k, k))
            and not is_noise_academic_term(k)
        }

    # Pass 2: Left/Right Branching Entropy verification on frequent_zh (only <= 3,500 grams!)
    surviving_zh_list: list[str] = []
    zh_doc_tf: dict[str, Counter[str]] = defaultdict(Counter)
    zh_docs: dict[str, set[str]] = defaultdict(set)
    zh_chunks: dict[str, set[str]] = defaultdict(set)
    if frequent_zh:
        left_nbrs: dict[str, Counter[str]] = defaultdict(Counter)
        right_nbrs: dict[str, Counter[str]] = defaultdict(Counter)
        max_len_freq = max(len(g) for g in frequent_zh)
        for chunk_id, doc_id, spans in chunk_cjk_spans:
            for span in spans:
                span_len = len(span)
                max_k = max_len_freq if span_len > max_len_freq else span_len
                for k in range(2, max_k + 1):
                    end_limit = span_len - k + 1
                    for i in range(end_limit):
                        gram = span[i : i + k]
                        if gram in frequent_zh:
                            left_ch = span[i - 1] if i > 0 else "^"
                            right_ch = span[i + k] if i + k < span_len else "$"
                            left_nbrs[gram][left_ch] += 1
                            right_nbrs[gram][right_ch] += 1
                            zh_doc_tf[gram][doc_id] += 1
                            zh_docs[gram].add(doc_id)
                            zh_chunks[gram].add(chunk_id)

        for gram in frequent_zh:
            f = zh_tf[gram]
            if not _is_boundary_complete_zh_phrase(f, left_nbrs[gram], right_nbrs[gram]):
                continue
            surviving_zh_list.append(gram)

    if use_stratified:
        # Phase 2 (Large-Corpus Fast Path): Run ONE exact C-level trie regex scan across ALL chunks
        # for top discovered ZH + EN candidates + all KG seeds so TF, DF, and chunk co-occurrence
        # maps are 100% exact over every single chunk in the corpus!
        zh_keep_n = max(480, top_n * 6)
        surviving_zh_list.sort(
            key=lambda g: (len(zh_docs[g]), zh_tf[g]),
            reverse=True,
        )
        final_zh_cands = surviving_zh_list[:zh_keep_n]

        en_docs_disc: dict[str, set[str]] = defaultdict(set)
        for _cid, did, local_en in chunk_en_counts:
            for key in local_en:
                if key in valid_en:
                    en_docs_disc[key].add(did)
        en_keep_n = max(360, top_n * 5)
        final_en_cands = sorted(
            [k for k in valid_en if k not in seed_seen],
            key=lambda k: (len(en_docs_disc[k]), en_tf[k]),
            reverse=True,
        )[:en_keep_n]

        # Partition all target keys into CJK (substring match) vs ASCII/Latin (word-boundary match)
        cjk_targets: list[str] = []
        ascii_targets: list[str] = []
        target_source_map: dict[str, str] = {}
        target_display_map: dict[str, str] = {}

        for s_disp, sk in cleaned_seed_pairs:
            target_source_map[sk] = "kg_entity"
            target_display_map[sk] = s_disp
            if _has_cjk(sk):
                cjk_targets.append(sk)
            else:
                ascii_targets.append(sk)
        for g in final_zh_cands:
            if g not in target_source_map:
                target_source_map[g] = "term_extraction"
                target_display_map[g] = g
                cjk_targets.append(g)
        for ek in final_en_cands:
            if ek not in target_source_map:
                target_source_map[ek] = "term_extraction"
                target_display_map[ek] = en_display_raw.get(ek, ek)
                ascii_targets.append(ek)

        cjk_sorted = sorted(set(cjk_targets), key=len, reverse=True)
        ascii_sorted = sorted(set(ascii_targets), key=len, reverse=True)

        # Build containment maps so shorter target terms inside matched longer terms still get credited
        cjk_sub_map: dict[str, list[str]] = {}
        for idx_l, long_k in enumerate(cjk_sorted):
            subs = [short_k for short_k in cjk_sorted[idx_l + 1 :] if short_k in long_k]
            if subs:
                cjk_sub_map[long_k] = subs
        ascii_sub_map: dict[str, list[str]] = {}
        for idx_l, long_k in enumerate(ascii_sorted):
            if " " not in long_k:
                continue
            long_padded = f" {long_k} "
            subs = [short_k for short_k in ascii_sorted[idx_l + 1 :] if f" {short_k} " in long_padded]
            if subs:
                ascii_sub_map[long_k] = subs

        cjk_trie_re = _build_trie_regex(cjk_sorted, ascii_word_boundary=False)
        ascii_trie_re = _build_trie_regex(ascii_sorted, ascii_word_boundary=True)

        for chunk_id, doc_id, text in chunk_records:
            if not text:
                continue
            # All target terms in cjk_trie_re / ascii_trie_re are already noise-filtered &
            # boundary-verified during discovery, so skip 25-regex scrubbing on 4M+ chars!
            text_lower = text.casefold()
            local_hits: Counter[str] = Counter()
            if cjk_trie_re is not None:
                for m_txt in cjk_trie_re.findall(text_lower):
                    local_hits[m_txt] += 1
                    subs = cjk_sub_map.get(m_txt)
                    if subs:
                        for sub_k in subs:
                            local_hits[sub_k] += 1
            if ascii_trie_re is not None:
                for m_txt in ascii_trie_re.findall(text_lower):
                    local_hits[m_txt] += 1
                    subs = ascii_sub_map.get(m_txt)
                    if subs:
                        for sub_k in subs:
                            local_hits[sub_k] += 1
            for tk, cnt in local_hits.items():
                term_tf[tk] += cnt
                term_doc_tf[tk][doc_id] += cnt
                term_docs[tk].add(doc_id)
                term_chunks[tk].add(chunk_id)
                term_source.setdefault(tk, target_source_map.get(tk, "term_extraction"))
                term_display.setdefault(tk, target_display_map.get(tk, tk))
    else:
        # Small/Medium Corpus Exact Path (<= 600k chars): populate directly from full-corpus passes
        if cleaned_seed_pairs:
            cjk_seeds = [sk for _, sk in cleaned_seed_pairs if _has_cjk(sk)]
            ascii_seeds = [sk for _, sk in cleaned_seed_pairs if not _has_cjk(sk)]
            seed_sub_map: dict[str, list[str]] = {}
            all_seed_keys = [sk for _, sk in cleaned_seed_pairs]
            for idx_l, long_k in enumerate(all_seed_keys):
                subs = [short_k for short_k in all_seed_keys[idx_l + 1 :] if short_k in long_k]
                if subs:
                    seed_sub_map[long_k] = subs
            cjk_seed_re = _build_trie_regex(cjk_seeds, ascii_word_boundary=False)
            ascii_seed_re = _build_trie_regex(ascii_seeds, ascii_word_boundary=False)
            for chunk_id, doc_id, text in chunk_records:
                if not text:
                    continue
                text_lower = _scrub_text_for_term_extraction(text).casefold()
                local_seed_hits: Counter[str] = Counter()
                if cjk_seed_re is not None:
                    for m_txt in cjk_seed_re.findall(text_lower):
                        local_seed_hits[m_txt] += 1
                        for sub_k in seed_sub_map.get(m_txt, ()):
                            local_seed_hits[sub_k] += 1
                if ascii_seed_re is not None:
                    for m_txt in ascii_seed_re.findall(text_lower):
                        local_seed_hits[m_txt] += 1
                        for sub_k in seed_sub_map.get(m_txt, ()):
                            local_seed_hits[sub_k] += 1
                for sk, cnt in local_seed_hits.items():
                    term_tf[sk] += cnt
                    term_doc_tf[sk][doc_id] += cnt
                    term_docs[sk].add(doc_id)
                    term_chunks[sk].add(chunk_id)
                    term_source[sk] = "kg_entity"
                    term_display.setdefault(sk, seed_display_map[sk])

        if valid_en:
            for chunk_id, doc_id, local_en in chunk_en_counts:
                for key, cnt in local_en.items():
                    if key in valid_en:
                        term_tf[key] += cnt
                        term_doc_tf[key][doc_id] += cnt
                        term_docs[key].add(doc_id)
                        term_chunks[key].add(chunk_id)
                        term_source.setdefault(key, "term_extraction")
                        term_display.setdefault(key, en_display_raw.get(key, key))

        for gram in surviving_zh_list:
            term_tf[gram] = zh_tf[gram]
            term_doc_tf[gram] = zh_doc_tf[gram]
            term_docs[gram] = zh_docs[gram]
            term_chunks[gram] = zh_chunks[gram]
            term_source.setdefault(gram, "term_extraction")
            term_display.setdefault(gram, gram)

    # Compute corpus-level language share by document (not raw char count!) so 1 long English paper
    # does not skew bilingual concept unification in a predominantly Chinese corpus.
    zh_doc_count = sum(1 for did in set(doc_cjk_chars) | set(doc_latin_chars) if doc_cjk_chars[did] * 2 >= doc_latin_chars[did])
    corpus_zh_ratio = zh_doc_count / max(1, total_docs)
    _unify_corpus_mined_acronyms(
        acr_to_zh, acr_to_en, acr_display, term_tf, term_doc_tf, term_docs, term_chunks, term_source, term_display, corpus_zh_ratio
    )
    _unify_bilingual_synonyms(
        term_tf, term_doc_tf, term_docs, term_chunks, term_source, term_display, corpus_zh_ratio
    )
    _fold_english_plurals(
        term_tf, term_doc_tf, term_docs, term_chunks, term_source, term_display
    )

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

    def _effective_doc_capped_tf(key: str) -> float:
        per_doc = term_doc_tf.get(key)
        if not per_doc:
            return float(term_tf[key])
        return sum(1.0 + math.log1p(cnt) for cnt in per_doc.values())

    def _prelim_luhn_score(key: str) -> float:
        df = len(term_docs[key])
        eff_tf = _effective_doc_capped_tf(key)
        len_w = _semantic_length_weight(key, term_display.get(key, key))
        luhn_w = _luhn_consensus_specificity(df, total_docs)
        return luhn_w * math.log1p(eff_tf * len_w)

    # Stratified candidate pool: keep BOTH top KG semantic entities AND top statistical multi-word
    # phrases ranked by Luhn resolving power so neither ubiquitous 2-char Chinese words nor single-doc
    # English explosions can evict real domain concepts before C-Value nested-phrase pruning!
    kg_cands = [k for k in candidates if term_source.get(k) == "kg_entity"]
    stat_cands = [k for k in candidates if term_source.get(k) != "kg_entity"]
    kg_cands.sort(key=_prelim_luhn_score, reverse=True)
    stat_cands.sort(key=_prelim_luhn_score, reverse=True)
    pool = list(dict.fromkeys([*kg_cands[:450], *stat_cands[:450]]))
    pool_set = set(pool)

    super_counts: dict[str, list[int]] = defaultdict(list)
    for longer in sorted(pool, key=len, reverse=True):
        f_long = term_tf[longer]
        if f_long < 2:
            continue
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
        eff_tf = _effective_doc_capped_tf(key)
        is_seed = term_source.get(key) == "kg_entity"
        is_en_unigram = (not _has_cjk(key)) and (" " not in key)
        display_text = term_display.get(key, key)
        is_acronym = is_en_unigram and display_text.isupper() and len(key) <= 8
        len_w = _semantic_length_weight(key, display_text)

        supers = super_counts.get(key, [])
        if supers:
            avg_super_tf = sum(supers) / len(supers)
            max_super_tf = max(supers)
            total_super_tf = sum(supers)
            if is_en_unigram and not is_acronym and not is_seed:
                if max_super_tf >= tf * 0.35 or total_super_tf >= tf * 0.55:
                    continue
                indep_ratio = max(0.15, (tf - max(avg_super_tf, max_super_tf * 0.85)) / max(1.0, tf))
                c_factor = len_w * eff_tf * indep_ratio
            elif not is_seed:
                independent_tf = tf - max(avg_super_tf, max_super_tf * 0.85)
                if independent_tf < max(1.0, tf * 0.32):
                    continue
                indep_ratio = max(0.15, independent_tf / max(1.0, tf))
                c_factor = len_w * eff_tf * indep_ratio
            else:
                c_factor = len_w * eff_tf
        else:
            c_factor = len_w * eff_tf

        idf = math.log((total_docs + 1.5) / (df + 0.5)) + 1.0
        tfidf = round(math.log1p(tf) * idf, 4)

        # Luhn (1958) Resolving Power × C-Value × KG Semantic Authority:
        # Balances cross-document consensus (anti-outlier) with topical specificity (anti-ubiquity).
        luhn_w = _luhn_consensus_specificity(df, total_docs)
        seed_boost = 1.45 if is_seed else 1.0
        salience = luhn_w * math.log1p(c_factor) * seed_boost

        scored_terms.append(
            {
                "key": key,
                "term": display_text,
                "frequency": int(tf),
                "effective_tf": round(eff_tf, 3),
                "doc_frequency": int(df),
                "chunk_frequency": int(cf),
                "tfidf": tfidf,
                "salience": salience,
                "source": term_source.get(key, "term_extraction"),
                "doc_ids": sorted(term_docs[key]),
            }
        )

    scored_terms.sort(
        key=lambda item: (
            1 if (total_docs >= 4 and item["doc_frequency"] >= 2) else 0,
            item["salience"],
            item["doc_frequency"],
            item["effective_tf"],
        ),
        reverse=True,
    )

    # Multi-document consensus floor (CiteSpace / VOSviewer standard):
    # In corpora with >= 8 documents, never pad top_n with df == 1 single-document narrative fragments
    # once a substantial set (>= 18) of cross-document terms (df >= 2) already exists!
    if total_docs >= 8:
        multi_doc_terms = [it for it in scored_terms if it["doc_frequency"] >= 2]
        if len(multi_doc_terms) >= min(18, top_n):
            scored_terms = multi_doc_terms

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
                if overlap >= 0.72:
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
    use_ai_refine: bool = True,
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
    term_cache_key = (str(workspace_id), str(project_id or ""), doc_sig, seed_sig, top_n, min_freq, bool(use_ai_refine))
    now_ts = time.monotonic()
    cached = _COOC_TERM_CACHE.get(term_cache_key)
    ai_refined_terms = False

    if cached and (now_ts - cached[0]) < _COOC_TERM_CACHE_TTL_SEC:
        chunk_count, all_chunk_ids_set, chunk_to_doc, selected_terms, term_chunks_map, ai_refined_terms = cached[1]
    else:
        raw_chunks = await load_lightweight_parent_chunks(db, doc_ids)
        chunk_records = [(cid, did, text) for cid, did, _, _, text in raw_chunks]
        chunk_count = len(chunk_records)
        all_chunk_ids_set = {cid for cid, _, _ in chunk_records}
        chunk_to_doc = {cid: did for cid, did, _ in chunk_records}
        pool_n = min(140, max(top_n, int(top_n * 1.45))) if use_ai_refine else top_n
        selected_terms, term_chunks_map = await asyncio.to_thread(
            _extract_candidate_terms_from_corpus,
            chunk_records,
            seed_terms,
            pool_n,
            min_freq,
        )
        if use_ai_refine and selected_terms:
            from .graph_ai import refine_cooccurrence_terms_with_ai

            selected_terms, term_chunks_map, ai_refined_terms = await refine_cooccurrence_terms_with_ai(
                selected_terms,
                term_chunks_map,
                top_n=top_n,
            )
        else:
            selected_terms = selected_terms[:top_n]
            term_chunks_map = {it["key"]: term_chunks_map.get(it["key"], set()) for it in selected_terms}
        if len(_COOC_TERM_CACHE) >= 24:
            _COOC_TERM_CACHE.clear()
        _COOC_TERM_CACHE[term_cache_key] = (
            now_ts,
            (chunk_count, all_chunk_ids_set, chunk_to_doc, selected_terms, term_chunks_map, ai_refined_terms),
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

        # Document-calibrated co-occurrence: count distinct co-occurring documents + sublinear
        # intra-document bonus so 1 long paper repeating 20 terms in 30 chunks cannot create a
        # synthetic clique that hijacks the Core of a multi-document corpus.
        pair_co: Counter[tuple[str, str]] = Counter()
        pair_doc_chunks: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        for cid, terms_in_chunk in chunk_to_terms.items():
            if len(terms_in_chunk) < 2:
                continue
            did = chunk_to_doc.get(cid, "")
            unique_sorted = sorted(set(terms_in_chunk))
            for u, v in itertools.combinations(unique_sorted, 2):
                pair_co[(u, v)] += 1
                if did:
                    pair_doc_chunks[(u, v)][did] += 1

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

        raw_edge_records: list[tuple[tuple[str, str], int, float, float, float, float, bool]] = []
        seen_pairs: set[tuple[str, str]] = set()
        use_doc_calibrated = len(docs) >= 3

        for (u, v), co_count in pair_co.most_common():
            pair = (u, v) if u < v else (v, u)
            is_bridge = pair in bridge_map
            if co_count < min_cooccurrence and not is_bridge:
                continue
            cf_u = max(1, len(term_chunks_map.get(u, set())))
            cf_v = max(1, len(term_chunks_map.get(v, set())))
            salton = co_count / math.sqrt(cf_u * cf_v)
            jaccard = co_count / max(1, cf_u + cf_v - co_count)
            if use_doc_calibrated and pair_doc_chunks.get(pair):
                calibrated = sum(1.0 + 0.20 * math.log1p(cnt - 1) for cnt in pair_doc_chunks[pair].values())
            else:
                calibrated = float(co_count)
            # Association strength (VOSviewer / CiteSpace Salton-calibrated backbone weight)
            assoc_w = salton * (1.0 + 0.65 * math.log1p(calibrated)) + (bridge_map[pair] if is_bridge else 0.0)
            raw_edge_records.append((pair, int(co_count), salton, jaccard, calibrated, assoc_w, is_bridge))
            seen_pairs.add(pair)

        for (u, v), bw in bridge_map.items():
            if (u, v) in seen_pairs:
                continue
            salton_b = min(0.99, bw / 3.0)
            raw_edge_records.append(((u, v), 0, salton_b, 0.0, bw, bw, True))
            seen_pairs.add((u, v))

        # CiteSpace / VOSviewer Backbone Sparsification:
        # When raw chunk co-occurrence produces an overly dense hairball (> 6 edges per node),
        # keep every cross-lingual bridge, every node's Top-K strongest semantic associations,
        # and high-Salton thematic links so Modularity Q, Silhouette S, and visual clarity stay publication-grade!
        backbone_limit = max(140, len(node_ids) * 7)
        if len(raw_edge_records) > backbone_limit and len(node_ids) >= 16:
            top_k_nbrs = max(5, min(8, round(len(node_ids) * 0.12)))
            nbr_edges: dict[str, list[tuple[float, tuple[str, str]]]] = defaultdict(list)
            for pair, co_count, salton, jaccard, calibrated, assoc_w, is_bridge in raw_edge_records:
                u, v = pair
                nbr_edges[u].append((assoc_w, pair))
                nbr_edges[v].append((assoc_w, pair))
            kept_pairs: set[tuple[str, str]] = set()
            for nid in node_ids:
                ranked_nbrs = sorted(nbr_edges.get(nid, ()), key=lambda x: x[0], reverse=True)
                for _, pair in ranked_nbrs[:top_k_nbrs]:
                    kept_pairs.add(pair)
            filtered_records = [
                rec
                for rec in raw_edge_records
                if rec[6] or rec[0] in kept_pairs or (rec[2] >= 0.26 and rec[1] >= 2)
            ]
        else:
            filtered_records = raw_edge_records

        edges_out: list[CooccurrenceEdgeOut] = []
        nx_edges: list[tuple[str, str, float]] = []
        for (u, v), co_count, salton, jaccard, calibrated, assoc_w, is_bridge in filtered_records:
            w = assoc_w if use_doc_calibrated else (calibrated + (bridge_map[(u, v)] if is_bridge else 0.0))
            edges_out.append(
                CooccurrenceEdgeOut(
                    source=u,
                    target=v,
                    co_count=co_count,
                    salton_cosine=round(salton, 4),
                    jaccard=round(jaccard, 4),
                    weight=round(w, 3),
                )
            )
            nx_edges.append((u, v, max(1e-4, w)))

        node_types = {
            item["key"]: ("领域实体" if item["source"] == "kg_entity" else "统计主题")
            for item in selected_terms
        }
        if use_doc_calibrated:
            node_weights = {
                item["key"]: float(item.get("salience", item["frequency"]))
                for item in selected_terms
            }
        else:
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

        ai_tag = " + AI 自适应同义词归并与噪音过滤" if ai_refined_terms else ""
        algo_summary = (
            f"方法论：中英文学术停用词与泛化二字词过滤 + 左右邻接熵边界检验 + 中英文同义概念对齐{ai_tag} + Luhn 共识—特异性加权（抑制单篇孤立刷频与全库泛化词）+ C-Value 嵌套剪枝；"
            f"基于 {len(docs)} 篇文献 / {chunk_count} 个段落窗口构建 Salton 余弦骨干共现网络（Top-K 关联稀疏化 + 跨语言语义桥接）；"
            f"采用自适应 Louvain 宏观社区聚类与 Dunning (1993) 对数似然率 (LLR) 聚类命名，"
            f"模块度 Q={analytics.modularity_q:.3f}，加权平均轮廓值 S={weighted_sil:.3f}（{analytics.community_count} 个聚类），"
            f"并结合 Luhn 主题显著度/加权度/PageRank/k-core 复合中心度执行 Core–Semicore–Semiperiphery–Periphery 四层核心—边缘划分。"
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
