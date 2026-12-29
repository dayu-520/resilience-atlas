from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from ..database import SessionLocal
from ..deps import require_membership
from ..llm import EmbeddingClient, LLMClient, LLMNotConfiguredError, get_embedding_client, get_llm_client
from ..models import Document, DocumentChunk, KGEntity, KGRelation, WorkspaceRole
from ..schemas import KGBuildStatusOut, KGCommunityOut, KGEdgeOut, KGNodeOut, KGStatsOut, KnowledgeGraphOut, LLRTermOut
from ..rag.lexical import tokenize_bilingual
from .analysis_snapshots import load_analysis_documents
from .bibliometrics import (
    compute_network_analytics,
    find_bilingual_bridge_pairs,
    is_noise_academic_term,
    matches_english_initialism,
)
from .citespace_metrics import rank_cluster_llr_terms

logger = logging.getLogger(__name__)

KG_ENTITY_TYPES: tuple[str, ...] = (
    "基础设施/设施装备",
    "应用场景/运行活动",
    "研究概念/理论",
    "评价指标",
    "研究方法/空间模型",
    "地理区域/案例地",
    "空间数据源",
    "政策/规划策略",
    "灾害/风险因子",
)

_ENTITY_TYPE_SET = frozenset(KG_ENTITY_TYPES)

# Authoritative domain definitions to prevent LLM acronym hallucinations (e.g. FATO/TLOF)
_AUTHORITATIVE_KG_DEFS: dict[str, tuple[str, str]] = {
    "最终进近和起飞区（FATO）": (
        "基础设施/设施装备",
        "Final Approach and Take-Off area（最终进近和起飞区），航空器完成进近最终阶段至悬停或着陆及开始起飞动作的限定区域。",
    ),
    "接地和离地区（TLOF）": (
        "基础设施/设施装备",
        "Touchdown and Lift-Off area（接地和离地区），航空器能够安全接地着陆或离地起飞的承载区。",
    ),
    "电动垂直起降航空器（eVTOL）": (
        "基础设施/设施装备",
        "Electric Vertical Take-Off and Landing aircraft（电动垂直起降航空器），采用电推进系统并具备垂直起降能力的低空飞行器。",
    ),
    "低空垂直起降场": (
        "基础设施/设施装备",
        "供电动垂直起降航空器（eVTOL）或无人驾驶航空器起降、停放、充电与运营保障的低空起降基础设施。",
    ),
    "eVTOL垂直起降场": (
        "基础设施/设施装备",
        "专用于电动垂直起降航空器（eVTOL）起降、停靠、能源补给与应急保障的垂直起降场站。",
    ),
    "无人驾驶航空器（无人机）": (
        "基础设施/设施装备",
        "无机载驾驶员操作、依靠遥控或自主控制系统飞行的航空器（UAV/Drone）。",
    ),
}

_CANONICAL_KG_ALIASES: dict[str, str] = {
    "fato": "最终进近和起飞区（FATO）",
    "最终进近和起飞区": "最终进近和起飞区（FATO）",
    "最终进近和起飞区(fato)": "最终进近和起飞区（FATO）",
    "最终进近和起飞区（fato）": "最终进近和起飞区（FATO）",
    "tlof": "接地和离地区（TLOF）",
    "接地和离地区": "接地和离地区（TLOF）",
    "接地离地区": "接地和离地区（TLOF）",
    "接地和离地区(tlof)": "接地和离地区（TLOF）",
    "接地和离地区（tlof）": "接地和离地区（TLOF）",
    "接地离地区(tlof)": "接地和离地区（TLOF）",
    "接地离地区（tlof）": "接地和离地区（TLOF）",
    "evtol起降场": "eVTOL垂直起降场",
    "evtol垂直起降场": "eVTOL垂直起降场",
    "电动垂直起降航空器（evtol）起降场": "eVTOL垂直起降场",
    "电动垂直起降航空器(evtol)起降场": "eVTOL垂直起降场",
    "低空垂直起降场": "低空垂直起降场",
    "低空起降场（点）": "低空垂直起降场",
    "低空起降场(点)": "低空垂直起降场",
    "低空起降场": "低空垂直起降场",
    "低空垂直起降设施": "低空垂直起降场",
    "低空起降设施": "低空垂直起降场",
    "起降场": "低空垂直起降场",
    "垂直起降场": "低空垂直起降场",
    "垂直起降场地": "低空垂直起降场",
    "起降场地": "低空垂直起降场",
    "evtol": "电动垂直起降航空器（eVTOL）",
    "电动垂直起降航空器": "电动垂直起降航空器（eVTOL）",
    "电动垂直起降飞行器": "电动垂直起降航空器（eVTOL）",
    "无人机": "无人驾驶航空器（无人机）",
    "无人驾驶航空器": "无人驾驶航空器（无人机）",
    "民用无人驾驶航空器": "无人驾驶航空器（无人机）",
    "uav": "无人驾驶航空器（无人机）",
}

_RELATION_CANONICAL_MAP: dict[str, str] = {
    "包括": "包含",
    "涵盖": "包含",
    "设有": "包含",
    "含有": "包含",
    "组成": "构成",
    "组成部分": "构成",
    "服务于": "服务",
    "服务对象": "服务",
    "面向": "服务",
    "配备": "配置",
    "设置": "配置",
    "配有": "配置",
    "安装": "配置",
    "关联": "相关",
    "有关": "相关",
    "要求": "约束",
    "需满足": "满足",
    "符合": "满足",
    "遵循": "依据",
    "参考": "依据",
    "基于": "依据",
    "位于": "部署于",
    "布设于": "部署于",
    "支撑": "支持",
    "保障": "支持",
}

_HALLUCINATED_DEF_RE = re.compile(
    r"Flight\s+Area\s+Take-?Off|Takeoff\s+and\s+Landing\s+Operating\s+Field",
    re.IGNORECASE,
)
_INFRA_NAME_RE = re.compile(
    r"(?:起降场|起降点|起降枢纽|起降基地|起降平台|停机坪|机坪|机巢|低空机站|通用机场|安全网|安全区|安全防护设施|"
    r"消防|灭火|救援器材|充电|充放电|供电|照明|标识|标志|风向标|"
    r"通信设备|导航设备|监视设备|通信导航|监视设施|气象设施|气象设备|感知设备|雷达|ADS-B|候机|航站楼|基础设施|FATO|TLOF|Vertiport|eVTOL|无人机|航空器|跑道|滑行道|机位|机库)",
    re.IGNORECASE,
)
_STRICT_EQUIP_RE = re.compile(
    r"(?:风向标|通信设备|导航设备|监视设备|低空机站|通用机场|安全防护设施|充放电设施|消防设备|救援器材|安全网|起降场|起降点|起降枢纽|FATO|TLOF)",
    re.IGNORECASE,
)
_ORG_POLICY_NAME_RE = re.compile(r"(?:行业协会|协会|委员会|管理局|监管机构)$")
_ACTIVITY_NAME_RE = re.compile(
    r"(?:城市通勤|通勤|应急救援|低空物流|物流配送|医疗物资|医疗救护|医疗运输|空中游览|文旅观光|公共安全|巡检|飞行活动|低空出行|载货运输|载人运输|低空运输|无人机配送)",
    re.IGNORECASE,
)
_CONSTRUCTION_SCAFFOLD_RE = re.compile(r"高处作业|防护栏杆|密目式安全立网|挡脚板|安全平网|脚手架|临边作业|洞口作业")
_AVIATION_QUERY_RE = re.compile(r"起降|FATO|TLOF|净空|无人机|eVTOL|低空|vertiport|安全区|退距", re.I)
_INDICATOR_NAME_RE = re.compile(
    r"(?:可用性|可达性|覆盖率|密度|坡度|尺寸|宽度|高度|距离|承载力|噪声|声级|分贝|功率|容量|收益率|利率|指数|指标|比例|比率|"
    r"equity|accessibility|availability|demand|radius|capacity|noise|metric|indicator|index|ratio|rate|score)",
    re.IGNORECASE,
)

# Universal domain-agnostic ontology arbitration patterns driven by entity description head-nouns
_DESC_RISK_RE = re.compile(
    r"(?:灾害|风险|灾情|极端|内涝|洪涝|暴雨|高温|热岛|干旱|污染|地震|滑坡|台风|故障|事故|隐患|危机|灾害链|"
    r"\b(?:hazard|disaster|risk|flood|heat\s+island|pollution|earthquake|extreme|failure|crisis|drought)\b)",
    re.IGNORECASE,
)
_DESC_METRIC_RE = re.compile(
    r"(?:评价指标|评估指标|财务指标|核心指标|绩效指标|指标|收益率|比率|比例|指数|得分|精度|准确率|召回率|"
    r"\b(?:evaluation\s+metric|metric|indicator|return\s+on|index|ratio|rate|score|accuracy|precision|recall)\b)",
    re.IGNORECASE,
)
_DESC_DATASOURCE_RE = re.compile(
    r"(?:数据|影像|遥感|矢量|栅格|点云|数据库|语料|数据集|监测网|传感器数据|清单数据|"
    r"\b(?:dataset|database|data\s+source|imagery|remote\s+sensing|corpus|gis\s+data|satellite|census|survey\s+data)\b)",
    re.IGNORECASE,
)
_DESC_MODEL_RE = re.compile(
    r"(?:深度学习模型|机器学习模型|神经网络|空间模型|水动力模型|数值模型|计算模型|分析模型|算法|模型|建模方法|"
    r"实验方法|扩增技术|检测技术|成像技术|基因编辑技术|分析技术|控制算法|技术|方法|机理|"
    r"\b(?:neural\s+network|deep\s+learning|machine\s+learning|algorithm|architecture|model|simulation|"
    r"parser|classifier|imaging\s+technique|technique|assay|protocol|method|methodology|reaction|amplification)\b)",
    re.IGNORECASE,
)
_DESC_INFRA_RE = re.compile(
    r"(?:基础设施|工程设施|绿地设施|储能设施|配套设施|公共设施|硬件设施|设备|装备|电站|电厂|场站|管网|铺装|装置|设施|"
    r"\b(?:infrastructure|facility|facilities|station|equipment|plant|hardware|device|power\s+plant)\b)",
    re.IGNORECASE,
)
_DESC_POLICY_RE = re.compile(
    r"(?:开发模式|规划方法|规划策略|治理体系|评估体系|管理制度|政策体系|建设理念|政策|法规|条例|规范|规划|"
    r"\b(?:planning\s+approach|development\s+mode|governance|policy|regulation|strategy|management\s+approach)\b)",
    re.IGNORECASE,
)
_ACR_PAREN_RE = re.compile(r"^(?P<base>.+?)\s*[（(]\s*(?P<acr>[A-Za-z][A-Za-z0-9\-]{1,7})\s*[）)]$")
_EN_PHRASE_SPAN_RE = re.compile(r"\b[A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+){1,6}\b")
_ZH_IN_DESC_PAIR_RE = re.compile(
    r"(?:(?P<en1>[A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+){1,6})\s*[（(,，]\s*(?P<zh1>[\u4e00-\u9fff]{2,12})\s*[）)]?|"
    r"(?P<zh2>[\u4e00-\u9fff]{2,12})\s*[（(]\s*(?P<en2>[A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+){1,6})\s*[）)])"
)


def _extract_primary_acronym(name: str) -> str | None:
    s = (name or "").strip()
    m = _ACR_PAREN_RE.match(s)
    if m:
        cand = m.group("acr").strip()
        if sum(1 for ch in cand if ch.isupper()) >= 2:
            return cand
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9\-]{1,7}", s) and sum(1 for ch in s if ch.isupper()) >= 2:
        return s
    return None


def verify_acronym_expansion_grounded(
    name: str,
    description: str,
    source_text: str | None,
) -> str:
    """Domain-agnostic Grounded Acronym Guard:
    When an acronym entity's description claims an English multi-word expansion matching its initialism
    (e.g. `CIM -> City Internet Matrix`, `MRI -> Magnetic Radiation Index`), verify that the expansion
    actually appears in the source document text; otherwise strip the hallucinated expansion!"""
    desc = (description or "").strip()
    if not desc or not source_text:
        return desc
    acr = _extract_primary_acronym(name)
    if not acr:
        return desc

    src_norm = re.sub(r"[\s\-_/]+", " ", source_text).casefold()
    src_words = set(re.findall(r"[a-z]{2,}", src_norm))

    cleaned = desc
    for m in list(_EN_PHRASE_SPAN_RE.finditer(desc)):
        phrase = m.group(0).strip()
        # Check if this phrase (or a prefix/suffix sub-phrase) is an expansion of `acr`
        words = phrase.split()
        matched_exp = ""
        for i in range(len(words)):
            for j in range(len(words), i + 1, -1):
                sub = " ".join(words[i:j])
                if matches_english_initialism(acr, sub):
                    matched_exp = sub
                    break
            if matched_exp:
                break
        if not matched_exp:
            continue
        exp_norm = re.sub(r"[\s\-_/]+", " ", matched_exp).casefold()
        exp_content = [
            w for w in re.findall(r"[a-z]{2,}", exp_norm)
            if w not in {"of", "and", "the", "for", "in", "on", "to", "with", "by", "at", "an"}
        ]
        grounded = (exp_norm in src_norm) or (
            bool(exp_content) and sum(1 for w in exp_content if w in src_words) / len(exp_content) >= 0.75
        )
        if not grounded:
            # Strip the hallucinated English expansion plus any immediately attached parenthetical Chinese gloss
            cleaned = re.sub(
                re.escape(matched_exp) + r"(?:\s*[（(][^（）()]{1,24}[）)])?",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
    if cleaned == desc:
        return desc
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ，。,.;；:：()（）")
    if not cleaned and desc:
        return "原文未提供英文全称定义"
    return cleaned


def _infer_universal_entity_type(name: str, etype: str, desc: str) -> str:
    """Domain-agnostic description-driven ontology arbitration across all 9 KG entity types."""
    combined = f"{name} {desc}"
    # 1. Enforce Risk & Spatial Data Source Invariants:
    #    - Never retain '灾害/风险因子' without actual risk/hazard semantics
    #    - Never retain '空间数据源' without actual data/imagery/dataset semantics
    if etype == "灾害/风险因子" and not _DESC_RISK_RE.search(combined):
        etype = "研究概念/理论"
    if etype == "空间数据源" and not _DESC_DATASOURCE_RE.search(combined):
        etype = "研究概念/理论"

    # 2. High-confidence description/name cues (ordered by specificity)
    if _DESC_RISK_RE.search(combined) and etype == "灾害/风险因子":
        return "灾害/风险因子"
    if _DESC_INFRA_RE.search(combined) and not _DESC_MODEL_RE.search(desc):
        if etype in {"研究方法/空间模型", "空间数据源", "地理区域/案例地", "灾害/风险因子", "研究概念/理论"}:
            return "基础设施/设施装备"
    if _DESC_METRIC_RE.search(combined) and not _DESC_POLICY_RE.search(desc):
        if etype in {"研究概念/理论", "灾害/风险因子", "空间数据源"}:
            return "评价指标"
    if _DESC_MODEL_RE.search(combined) and not _DESC_INFRA_RE.search(combined):
        if etype in {"空间数据源", "研究概念/理论", "地理区域/案例地", "灾害/风险因子"}:
            return "研究方法/空间模型"
    if _DESC_POLICY_RE.search(combined):
        if etype in {"研究概念/理论", "灾害/风险因子", "空间数据源"}:
            return "政策/规划策略"
    return etype


def canonical_kg_entity_name(raw_name: str) -> str:
    """Normalize whitespace/parens and map known synonym variants to one canonical KG entity name."""
    cleaned = re.sub(r"\s+", " ", (raw_name or "")).strip()
    if not cleaned:
        return ""
    # Remove stray spaces between ASCII and CJK (e.g. 'eVTOL 起降场' -> 'eVTOL起降场')
    compact_key = re.sub(r"\s+", "", cleaned).replace("(", "（").replace(")", "）").casefold()
    if compact_key in _CANONICAL_KG_ALIASES:
        return _CANONICAL_KG_ALIASES[compact_key]
    # Also collapse stray ASCII-CJK boundary space for consistent display
    if any("\u4e00" <= ch <= "\u9fff" for ch in cleaned):
        cleaned = re.sub(r"(?<=[A-Za-z0-9])\s+(?=[\u4e00-\u9fff])|(?<=[\u4e00-\u9fff])\s+(?=[A-Za-z0-9])", "", cleaned)
    return cleaned


def normalize_kg_relation_type(raw_rel: str) -> str:
    cleaned = re.sub(r"\s+", " ", (raw_rel or "")).strip()
    return _RELATION_CANONICAL_MAP.get(cleaned, cleaned or "相关")


def _is_legacy_fixed_type(raw_type: str | None) -> bool:
    return (raw_type or "").strip() in _ENTITY_TYPE_SET


def _clean_dynamic_type_label(raw_type: str | None) -> str:
    cleaned = re.sub(r"\s+", " ", (raw_type or "")).strip(" \t\r\n：:、，,。;；\"'“”()（）[]【】")
    return cleaned[:24]


def sanitize_kg_entity(
    name: str,
    entity_type: str,
    description: str,
    *,
    source_text: str | None = None,
    allowed_types: Sequence[str] | None = None,
    dynamic_schema: bool = False,
) -> tuple[str, str, str]:
    """Enforce canonical naming, grounded acronym verification, and dynamic/legacy entity typing."""
    canon_name = canonical_kg_entity_name(name)
    raw_cleaned_type = _clean_dynamic_type_label(entity_type)
    desc = (description or "").strip()

    # Dynamic corpus-induced category path: preserve domain-authentic types discovered from the uploaded corpus.
    use_dynamic = bool(
        dynamic_schema
        or allowed_types
        or (raw_cleaned_type and not _is_legacy_fixed_type(raw_cleaned_type) and len(raw_cleaned_type) > 4)
    )
    if use_dynamic:
        etype = _normalize_entity_type(raw_cleaned_type, allowed_types=allowed_types, dynamic=True)
        if canon_name in _AUTHORITATIVE_KG_DEFS:
            _auth_type, auth_desc = _AUTHORITATIVE_KG_DEFS[canon_name]
            if not desc or _HALLUCINATED_DEF_RE.search(desc) or len(desc) < 12:
                desc = auth_desc
        else:
            if _HALLUCINATED_DEF_RE.search(desc):
                desc = _HALLUCINATED_DEF_RE.sub("", desc).strip(" ，。,.;；()")
            if source_text is not None:
                desc = verify_acronym_expansion_grounded(canon_name, desc, source_text)
        return canon_name, etype, desc

    # Legacy fixed-9-type compatibility path (for pre-existing DB rows & legacy unit tests)
    etype = _normalize_entity_type(entity_type)
    if canon_name in _AUTHORITATIVE_KG_DEFS:
        auth_type, auth_desc = _AUTHORITATIVE_KG_DEFS[canon_name]
        if not desc or _HALLUCINATED_DEF_RE.search(desc) or len(desc) < 12:
            desc = auth_desc
        etype = auth_type
    else:
        if _HALLUCINATED_DEF_RE.search(desc):
            desc = _HALLUCINATED_DEF_RE.sub("", desc).strip(" ，。,.;；()")
        if source_text is not None:
            desc = verify_acronym_expansion_grounded(canon_name, desc, source_text)
        if _ORG_POLICY_NAME_RE.search(canon_name):
            etype = "政策/规划策略"
        elif _ACTIVITY_NAME_RE.search(canon_name) and etype in {"灾害/风险因子", "评价指标", "研究方法/空间模型", "空间数据源", "基础设施/设施装备"}:
            etype = "应用场景/运行活动"
        elif _STRICT_EQUIP_RE.search(canon_name):
            etype = "基础设施/设施装备"
        elif _INFRA_NAME_RE.search(canon_name) and etype in {"研究方法/空间模型", "空间数据源", "地理区域/案例地", "政策/规划策略", "灾害/风险因子"}:
            etype = "基础设施/设施装备"
        elif _INDICATOR_NAME_RE.search(canon_name) and etype == "灾害/风险因子":
            etype = "评价指标"
        else:
            etype = _infer_universal_entity_type(canon_name, etype, desc)

    return canon_name, etype, desc

_INVALID_SECTION_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:(?:\d+(?:\.\d+)*|[一二三四五六七八九十]+)[\.、\s]+)?(?:references|bibliography|works\s+cited|acknowledgements?|appendix|参\s*考\s*文\s*献|致\s*谢|附\s*录|作者简介)\b",
    re.IGNORECASE,
)

# High-throughput concurrency guard (inspired by Yuxi-Know / LightRAG parallel extraction)
_KG_LLM_SEMAPHORE = asyncio.Semaphore(6)

# Pack adjacent chunks into dense macro-windows so each paper needs <=4 LLM calls instead of 16
_KG_WINDOW_TARGET_CHARS = 3800
_KG_MAX_WINDOWS_PER_DOC = 4
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)

# In-memory background build status per workspace
_BUILD_STATUS: dict[uuid.UUID, dict[str, Any]] = {}
_BUILD_TASKS: dict[uuid.UUID, asyncio.Task[None]] = {}
_EMBED_TASKS: dict[uuid.UUID, asyncio.Task[None]] = {}


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _cosine_sim(a: list[float], b: Any) -> float:
    if not a or b is None:
        return 0.0
    try:
        b_list = list(b)
    except TypeError:
        return 0.0
    if len(a) != len(b_list) or not b_list:
        return 0.0
    dot = sum(x * float(y) for x, y in zip(a, b_list))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b_list))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def _is_valid_kg_section(section_title: str | None, content: str | None) -> bool:
    text = (content or "").strip()
    if len(text) < 80:
        return False
    title = (section_title or "").strip()
    if title and _INVALID_SECTION_RE.match(title):
        return False
    first_line = text.splitlines()[0].strip() if text else ""
    if first_line and _INVALID_SECTION_RE.match(first_line):
        return False
    return True


def _normalize_entity_type(
    raw_type: str | None,
    *,
    allowed_types: Sequence[str] | None = None,
    dynamic: bool = False,
) -> str:
    cleaned = _clean_dynamic_type_label(raw_type)
    if allowed_types:
        valid_allowed = [_clean_dynamic_type_label(t) for t in allowed_types if _clean_dynamic_type_label(t)]
        if cleaned and valid_allowed:
            norm_clean = re.sub(r"[\s/\-—–·_]+", "", cleaned).casefold()
            for cand in valid_allowed:
                if cleaned == cand or norm_clean == re.sub(r"[\s/\-—–·_]+", "", cand).casefold():
                    return cand
            # Partial containment match against a unique induced category
            sub_matches = [
                cand
                for cand in valid_allowed
                if norm_clean and (norm_clean in re.sub(r"[\s/\-—–·_]+", "", cand).casefold()
                                   or re.sub(r"[\s/\-—–·_]+", "", cand).casefold() in norm_clean)
            ]
            if len(sub_matches) == 1:
                return sub_matches[0]
        if len(cleaned) >= 2:
            return cleaned
        return valid_allowed[0] if valid_allowed else "核心概念"

    if dynamic:
        return cleaned if len(cleaned) >= 2 else "核心概念"

    if cleaned in _ENTITY_TYPE_SET:
        return cleaned
    if not cleaned:
        return "核心概念"
    mapping = {
        "设施": "基础设施/设施装备",
        "装备": "基础设施/设施装备",
        "基建": "基础设施/设施装备",
        "场景": "应用场景/运行活动",
        "应用": "应用场景/运行活动",
        "运行": "应用场景/运行活动",
        "活动": "应用场景/运行活动",
        "概念": "研究概念/理论",
        "理论": "研究概念/理论",
        "指标": "评价指标",
        "方法": "研究方法/空间模型",
        "模型": "研究方法/空间模型",
        "空间模型": "研究方法/空间模型",
        "地理区域": "地理区域/案例地",
        "区域": "地理区域/案例地",
        "案例地": "地理区域/案例地",
        "数据": "空间数据源",
        "数据源": "空间数据源",
        "政策": "政策/规划策略",
        "规划": "政策/规划策略",
        "策略": "政策/规划策略",
        "灾害": "灾害/风险因子",
        "风险": "灾害/风险因子",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    if len(cleaned) >= 2:
        return cleaned
    return "核心概念"


def _pack_chunks_for_kg(
    chunks: list[DocumentChunk],
    target_chars: int = _KG_WINDOW_TARGET_CHARS,
    max_windows: int = _KG_MAX_WINDOWS_PER_DOC,
) -> list[dict[str, Any]]:
    """Pack adjacent valid chunks into dense macro-windows to minimize LLM roundtrips
    while preserving full document coverage (abstract, methods, results, conclusions)."""
    if not chunks:
        return []

    raw_windows: list[dict[str, Any]] = []
    cur_parts: list[str] = []
    cur_titles: list[str] = []
    cur_chunk_ids: list[str] = []
    cur_len = 0

    for ch in chunks:
        text = (ch.content or "").strip()
        if not text:
            continue
        title = (ch.section_title or "").strip()
        block = f"【{title}】\n{text}" if title else text
        block = block[:target_chars]
        if cur_parts and cur_len + len(block) + 2 > target_chars:
            raw_windows.append(
                {
                    "section_title": " / ".join(dict.fromkeys(cur_titles))[:120] or "正文",
                    "content": "\n\n".join(cur_parts),
                    "chunk_ids": cur_chunk_ids,
                }
            )
            cur_parts = []
            cur_titles = []
            cur_chunk_ids = []
            cur_len = 0
        cur_parts.append(block)
        if title:
            cur_titles.append(title)
        cur_chunk_ids.append(str(ch.id))
        cur_len += len(block) + 2

    if cur_parts:
        raw_windows.append(
            {
                "section_title": " / ".join(dict.fromkeys(cur_titles))[:120] or "正文",
                "content": "\n\n".join(cur_parts),
                "chunk_ids": cur_chunk_ids,
            }
        )

    if len(raw_windows) <= max_windows:
        return raw_windows

    # Uniformly sample across beginning, middle, and conclusion so long papers stay fast yet representative
    if max_windows <= 1:
        return [raw_windows[0]]
    step = (len(raw_windows) - 1) / (max_windows - 1)
    selected_indices = sorted({round(i * step) for i in range(max_windows)})
    return [raw_windows[i] for i in selected_indices]


async def _call_llm_with_backoff(
    llm_client: LLMClient,
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
    max_retries: int = 3,
    max_tokens: int = 1200,
) -> str:
    last_exc: Exception | None = None
    model_lower = (getattr(llm_client, "model", "") or "").lower()
    # Qwen3 on SiliconFlow enables verbose <think> reasoning by default; disable for rapid structured JSON extraction.
    extra_body: dict[str, Any] | None = {"enable_thinking": False} if "qwen3" in model_lower else None
    response_format: dict[str, Any] | None = {"type": "json_object"} if "reasoner" not in model_lower else None

    for attempt in range(max_retries + 1):
        try:
            async with _KG_LLM_SEMAPHORE:
                try:
                    res = await llm_client.complete(
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                        extra_body=extra_body,
                    )
                except TypeError:
                    # Compatibility with minimal mock LLM clients in unit tests
                    res = await llm_client.complete(messages, temperature=temperature)
            return res.content or ""
        except LLMNotConfiguredError:
            raise
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "rate" in msg or "too many" in msg or "timeout" in msg
            if attempt < max_retries and is_rate_limit:
                delay = min(8, 2 ** attempt)
                logger.warning("KG 抽取触发限流/超时，%ss 后重试 (attempt=%s): %s", delay, attempt + 1, exc)
                await asyncio.sleep(delay)
                continue
            raise
    if last_exc:
        raise last_exc
    return ""


def _parse_kg_json(
    raw: str,
    *,
    source_text: str | None = None,
    allowed_types: Sequence[str] | None = None,
    dynamic_schema: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    text = _THINK_TAG_RE.sub("", (raw or "")).strip()
    if not text:
        return [], []
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()

    data: dict[str, Any] | None = None
    json_match = re.search(r"\{[\s\S]*\}", text)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, dict):
                data = parsed
        except json.JSONDecodeError:
            data = None

    if data is None:
        # Lenient recovery if response was slightly truncated near token limit
        ent_items: list[dict[str, Any]] = []
        rel_items: list[dict[str, Any]] = []
        for m in re.finditer(r"\{[^{}]+\}", text):
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if "name" in obj and ("type" in obj or "entity_type" in obj):
                ent_items.append(obj)
            elif "source" in obj and "target" in obj and ("relation" in obj or "relation_type" in obj):
                rel_items.append(obj)
        if not ent_items and not rel_items:
            return [], []
        data = {"entities": ent_items, "relations": rel_items}

    entities: list[dict[str, str]] = []
    for item in data.get("entities") or []:
        if not isinstance(item, dict):
            continue
        name = re.sub(r"\s+", " ", str(item.get("name") or "")).strip()
        if not (2 <= len(name) <= 120) or is_noise_academic_term(name):
            continue
        name, etype, desc = sanitize_kg_entity(
            name,
            str(item.get("type") or item.get("entity_type") or ""),
            re.sub(r"\s+", " ", str(item.get("description") or "")).strip()[:600],
            source_text=source_text,
            allowed_types=allowed_types,
            dynamic_schema=dynamic_schema,
        )
        if not (2 <= len(name) <= 120) or is_noise_academic_term(name):
            continue
        entities.append({"name": name, "entity_type": etype, "description": desc})

    relations: list[dict[str, str]] = []
    for item in data.get("relations") or []:
        if not isinstance(item, dict):
            continue
        src = canonical_kg_entity_name(str(item.get("source") or ""))
        tgt = canonical_kg_entity_name(str(item.get("target") or ""))
        rel = normalize_kg_relation_type(str(item.get("relation") or item.get("relation_type") or ""))
        desc = re.sub(r"\s+", " ", str(item.get("description") or "")).strip()[:600]
        if src and tgt and rel and src.casefold() != tgt.casefold():
            relations.append({"source": src, "target": tgt, "relation_type": rel[:80], "description": desc})

    return entities, relations


async def induce_corpus_entity_schema(
    llm_client: LLMClient,
    doc_samples: list[dict[str, str]],
    *,
    existing_types: Sequence[str] | None = None,
    min_types: int = 5,
    max_types: int = 8,
) -> list[dict[str, str]]:
    """Dynamically induce domain-authentic KG entity categories from the uploaded corpus itself,
    instead of forcing a hardcoded fixed taxonomy across unrelated disciplines."""
    if not doc_samples or not getattr(llm_client, "is_configured", False):
        return []

    sample_lines: list[str] = []
    for idx, sample in enumerate(doc_samples[:14], start=1):
        title = (sample.get("title") or "未命名文献").strip()[:100]
        section = (sample.get("section") or "正文").strip()[:60]
        excerpt = re.sub(r"\s+", " ", (sample.get("excerpt") or "").strip())[:320]
        sample_lines.append(f"[{idx}] 《{title}》({section})：{excerpt}")

    existing_clean = [
        _clean_dynamic_type_label(t)
        for t in (existing_types or [])
        if _clean_dynamic_type_label(t)
    ][:10]
    existing_hint = (
        f"\n当前工作区已有实体类别供增量兼容参考：{'、'.join(existing_clean)}。"
        "若新文献属于同一主题可沿用合适类别；若出现新学科或新维度的核心内容，请自然补充或替换为更贴合本批文献的新类别。"
        if existing_clean
        else ""
    )

    system_prompt = (
        "你是跨学科知识图谱本体（Schema）归纳专家。请仔细阅读用户上传文献的标题与正文抽样，"
        f"完全依据这批文献的实际学科主题与内容结构，自动归纳出 {min_types}-{max_types} 个最贴合本批资料的核心实体类别。\n"
        "设计原则：\n"
        "1. 严禁套用与本批文献无关的固定行业分类；类别名称必须直接来自本批文献的真实领域视角（简洁中文 2-8 字，例如医学临床文献可归纳为「疾病与适应症」「药物与疗法」「生物标志物」「临床试验方法」「疗效指标」「作用机制」；商业财报可归纳为「核心业务」「财务指标」「风险因素」「监管政策」「竞争格局」；工程规划文献可归纳为「基础设施」「应用场景」「评价指标」「分析模型」「规划策略」等）；\n"
        "2. 各类别语义边界清晰、互斥，能覆盖本批文献绝大多数核心实体；\n"
        "3. 每个类别提供 15-35 字的简明边界说明，便于后续逐段抽取时归类一致。"
        f"{existing_hint}\n"
        '严格仅输出合法 JSON：{"categories":[{"name":"类别名","description":"该类别包含哪些核心实体"}]}'
    )
    user_prompt = "以下为本批待建图谱文献的抽样内容：\n\n" + "\n".join(sample_lines)

    try:
        raw = await _call_llm_with_backoff(
            llm_client,
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.1,
            max_tokens=900,
        )
    except Exception as exc:
        logger.warning("动态归纳语料实体类别失败，将回退开放式动态归类: %s", exc)
        return []

    text = _THINK_TAG_RE.sub("", (raw or "")).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    parsed: dict[str, Any] | None = None
    json_match = re.search(r"\{[\s\S]*\}", text)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None
    if not parsed:
        return []

    seen: set[str] = set()
    categories: list[dict[str, str]] = []
    for item in parsed.get("categories") or []:
        if isinstance(item, str):
            cname = _clean_dynamic_type_label(item)
            cdesc = ""
        elif isinstance(item, dict):
            cname = _clean_dynamic_type_label(str(item.get("name") or item.get("category") or ""))
            cdesc = re.sub(r"\s+", " ", str(item.get("description") or "")).strip()[:80]
        else:
            continue
        if not (2 <= len(cname) <= 16):
            continue
        ckey = cname.casefold()
        if ckey in seen:
            continue
        seen.add(ckey)
        categories.append({"name": cname, "description": cdesc})
        if len(categories) >= max_types:
            break
    return categories


async def _extract_chunk_kg(
    llm_client: LLMClient,
    doc_title: str,
    section_title: str | None,
    content: str,
    *,
    schema_categories: Sequence[dict[str, str]] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    allowed_names = [
        _clean_dynamic_type_label(c.get("name"))
        for c in (schema_categories or [])
        if isinstance(c, dict) and _clean_dynamic_type_label(c.get("name"))
    ]
    if allowed_names:
        cat_lines = "\n".join(
            f"- {c['name']}" + (f"：{c['description']}" if c.get("description") else "")
            for c in (schema_categories or [])
            if isinstance(c, dict) and _clean_dynamic_type_label(c.get("name"))
        )
        type_instruction = (
            "本批文献已根据内容自动归纳出以下实体类别，请优先将抽取出的实体归入最契合的类别（若文中出现明确的新核心大类且上述类别均无法涵盖，可补充一个 2-8 字简洁中文类别名）：\n"
            f"{cat_lines}\n"
        )
    else:
        type_instruction = (
            "请完全根据本文内容所属学科与主题，为每个实体赋予简洁规范的中文语义类别名（2-8 字，同一批概念保持类别名一致，例如「核心概念」「关键指标」「研究方法」「技术装备」「政策机制」或更贴合本文学科的专属类别名）。\n"
        )

    system_prompt = (
        "你是跨学科科研与知识管理图谱抽取专家。请依据给定文献正文，快速抽取高价值核心实体与机理/语义关系，严格仅输出合法 JSON。\n"
        f"{type_instruction}"
        "定义红线：严禁凭空编造英文缩写全称；若原文未给出英文全称，仅依据原文撰写简洁中文定义。\n"
        '格式：{"entities":[{"name":"实体名","type":"实体类别名","description":"<=45字定义"}],'
        '"relations":[{"source":"源实体","target":"目标实体","relation":"简短规范动词（如包含/构成/配置/服务/约束/影响/支持/依据/用于/驱动）","description":"<=45字依据"}]}\n'
        "严格过滤：禁止抽取国家/行业/地方/团体标准编号（如GB 50016、DB 43/T 2511—2022、MH/T 5001）、图表与条款编号（如表4.2.2、图1.1、附录A、第X条）、纯数值单位（如30 min、12 h）、规范条文套话（如符合下列规定、现行国家标准、条文说明）、无意义泛词（如本文、本研究、新方法、实验结果）及整句论文标题。\n"
        "要求：每段抽取6-10个高价值核心实体与8-12条核心关系，尽量构建概念间的连通关系网络，source/target必须严格匹配entities中的name。"
    )
    user_prompt = (
        f"文献：《{doc_title}》\n"
        f"章节：{section_title or '正文'}\n"
        f"内容：\n{content[:_KG_WINDOW_TARGET_CHARS]}"
    )
    raw = await _call_llm_with_backoff(
        llm_client,
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.0,
        max_tokens=1200,
    )
    return _parse_kg_json(
        raw,
        source_text=content,
        allowed_types=allowed_names or None,
        dynamic_schema=True,
    )


def _merge_id_list(existing: list[Any] | None, new_id: str) -> list[str]:
    items = [str(x) for x in (existing or []) if x]
    if new_id not in items:
        items.append(new_id)
    return items


def _has_current_provenance(
    row: KGEntity | KGRelation,
    allowed_doc_ids: set[str],
    chunk_owners: dict[str, str],
) -> bool:
    docs = {str(doc_id) for doc_id in (row.source_doc_ids or [])}
    chunks = {str(chunk_id) for chunk_id in (row.source_chunk_ids or [])}
    # Description, type, weight and embeddings are merged fields. They cannot be split by source.
    return bool(docs and docs <= allowed_doc_ids and {chunk_owners.get(cid) for cid in chunks} == docs)


async def _load_provenance_chunk_owners(
    db: AsyncSession,
    rows: list[KGEntity | KGRelation],
    allowed_doc_ids: set[str],
) -> dict[str, str]:
    chunk_ids: set[uuid.UUID] = set()
    for row in rows:
        docs = {str(doc_id) for doc_id in (row.source_doc_ids or [])}
        if docs and docs <= allowed_doc_ids:
            for chunk_id in row.source_chunk_ids or []:
                try:
                    chunk_ids.add(uuid.UUID(str(chunk_id)))
                except ValueError:
                    continue
    ids = list(chunk_ids)
    owners: dict[str, str] = {}
    for offset in range(0, len(ids), 5000):
        chunk_rows = await db.execute(select(DocumentChunk.id, DocumentChunk.document_id).where(
            DocumentChunk.id.in_(ids[offset:offset + 5000])
        ))
        owners.update((str(cid), str(did)) for cid, did in chunk_rows.all())
    return owners


async def _load_current_graph(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    allowed_doc_ids: set[str],
    *,
    include_embeddings: bool = False,
) -> tuple[list[KGEntity], list[KGRelation]]:
    if not allowed_doc_ids:
        return [], []
    entity_stmt = (
        select(KGEntity)
        .where(KGEntity.workspace_id == workspace_id)
        .order_by(KGEntity.mention_count.desc(), KGEntity.created_at.asc())
        .execution_options(populate_existing=True)
    )
    if not include_embeddings:
        entity_stmt = entity_stmt.options(defer(KGEntity.embedding))
    entities = list((await db.scalars(entity_stmt)).all())
    relations = list((await db.scalars(
        select(KGRelation)
        .where(KGRelation.workspace_id == workspace_id)
        .order_by(KGRelation.weight.desc())
        .execution_options(populate_existing=True)
    )).all())
    owners = await _load_provenance_chunk_owners(db, [*entities, *relations], allowed_doc_ids)
    entities = [ent for ent in entities if _has_current_provenance(ent, allowed_doc_ids, owners)]
    entity_ids = {ent.id for ent in entities}
    relations = [
        rel for rel in relations
        if rel.source_entity_id in entity_ids and rel.target_entity_id in entity_ids
        and _has_current_provenance(rel, allowed_doc_ids, owners)
    ]
    return entities, relations


async def build_workspace_knowledge_graph(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    doc_id: uuid.UUID | None = None,
    project_id: uuid.UUID | None = None,
    force: bool = False,
    auto_refine: bool = True,
    llm_client: LLMClient | None = None,
    embedding_client: EmbeddingClient | None = None,
    viewer_user_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    client = llm_client or get_llm_client()
    if not client.is_configured:
        raise LLMNotConfiguredError("尚未配置 LLM_API_KEY，无法抽取科研知识图谱")
    emb_client = embedding_client or get_embedding_client()

    include_unapproved = viewer_user_id is None
    if viewer_user_id is not None:
        membership = await require_membership(db, workspace_id, viewer_user_id)
        include_unapproved = membership.role == WorkspaceRole.owner
    docs = await load_analysis_documents(
        db,
        workspace_id,
        project_id=project_id,
        scope_doc_ids=[doc_id] if doc_id else None,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    # Reusing the workspace graph requires current provenance. A previously merged, stale row
    # must never have old fields carried forward when the source is indexed again.
    all_docs = await load_analysis_documents(db, workspace_id, include_unapproved=True)
    existing_entities, existing_relations = await _load_current_graph(
        db, workspace_id, {str(doc.id) for doc in all_docs}, include_embeddings=True
    )
    entity_by_key: dict[str, KGEntity] = {
        e.name.strip().casefold(): e for e in existing_entities
    }

    already_processed_doc_ids: set[str] = set()
    for ent in existing_entities:
        for did in ent.source_doc_ids or []:
            already_processed_doc_ids.add(str(did))

    if not force and doc_id is None:
        target_docs = [d for d in docs if str(d.id) not in already_processed_doc_ids]
    else:
        target_docs = list(docs)

    rel_by_key: dict[tuple[uuid.UUID, uuid.UUID, str], KGRelation] = {
        (r.source_entity_id, r.target_entity_id, r.relation_type.strip().casefold()): r
        for r in existing_relations
    }

    total_docs = len(target_docs)
    status_entry = _BUILD_STATUS.setdefault(workspace_id, {})
    status_entry.update(
        {
            "workspace_id": workspace_id,
            "status": "running",
            "progress": 0.0 if total_docs > 0 else 100.0,
            "processed_docs": 0,
            "total_docs": total_docs,
            "entities_created": 0,
            "relations_created": 0,
            "current_doc_title": None,
            "error": None,
            "updated_at": _now_utc(),
        }
    )

    if total_docs == 0:
        status_entry["status"] = "completed"
        status_entry["progress"] = 100.0
        status_entry["updated_at"] = _now_utc()
        return status_entry

    entities_created = 0
    relations_created = 0
    dirty_entities: dict[uuid.UUID, KGEntity] = {}

    # Prepare macro-windows for all target documents up front so extraction runs with
    # cross-document parallelism and smooth per-window progress & incremental commits.
    doc_windows_map: dict[uuid.UUID, int] = {}
    doc_completed_windows: dict[uuid.UUID, int] = {}
    extraction_jobs: list[tuple[Document, dict[str, Any]]] = []

    for doc in target_docs:
        parent_chunks = (
            await db.scalars(
                select(DocumentChunk)
                .where(
                    DocumentChunk.document_id == doc.id,
                    DocumentChunk.chunk_level == "parent",
                )
                .order_by(DocumentChunk.chunk_index.asc())
            )
        ).all()
        chunks = list(parent_chunks)
        if not chunks:
            chunks = list(
                (
                    await db.scalars(
                        select(DocumentChunk)
                        .where(DocumentChunk.document_id == doc.id)
                        .order_by(DocumentChunk.chunk_index.asc())
                    )
                ).all()
            )

        valid_chunks = [c for c in chunks if _is_valid_kg_section(c.section_title, c.content)]
        windows = _pack_chunks_for_kg(valid_chunks)
        doc_windows_map[doc.id] = len(windows)
        doc_completed_windows[doc.id] = 0
        for win in windows:
            extraction_jobs.append((doc, win))

    total_windows = len(extraction_jobs)
    processed_docs_count = sum(1 for d in target_docs if doc_windows_map.get(d.id, 0) == 0)
    status_entry["processed_docs"] = processed_docs_count
    if total_windows == 0:
        status_entry["status"] = "completed"
        status_entry["progress"] = 100.0
        status_entry["current_doc_title"] = None
        status_entry["updated_at"] = _now_utc()
        return status_entry

    # Phase 1: Dynamically induce corpus-specific entity categories from the uploaded documents
    # (instead of forcing a fixed domain taxonomy across unrelated corpora).
    status_entry["current_doc_title"] = "正在根据文献内容自动归纳图谱实体类别..."
    status_entry["progress"] = 3.0
    status_entry["updated_at"] = _now_utc()

    sample_briefs: list[dict[str, str]] = []
    if extraction_jobs:
        sample_count = min(14, len(extraction_jobs))
        step_idx = (len(extraction_jobs) - 1) / max(1, sample_count - 1) if sample_count > 1 else 0.0
        picked_indices = sorted({round(i * step_idx) for i in range(sample_count)})
        for idx in picked_indices:
            d_obj, w_obj = extraction_jobs[idx]
            sample_briefs.append(
                {
                    "title": d_obj.title,
                    "section": w_obj["section_title"],
                    "excerpt": w_obj["content"][:360],
                }
            )
    existing_type_counts = Counter(
        _clean_dynamic_type_label(e.entity_type)
        for e in existing_entities
        if _clean_dynamic_type_label(e.entity_type)
    )
    existing_ref_types = (
        [t for t, _ in existing_type_counts.most_common(8)]
        if (not force and existing_type_counts)
        else None
    )
    induced_schema = await induce_corpus_entity_schema(
        client,
        sample_briefs,
        existing_types=existing_ref_types,
    )

    status_entry["current_doc_title"] = target_docs[0].title
    status_entry["progress"] = 5.0
    status_entry["updated_at"] = _now_utc()

    async def _run_window_job(
        doc_obj: Document,
        win_obj: dict[str, Any],
    ) -> tuple[Document, dict[str, Any], list[dict[str, str]], list[dict[str, str]], Exception | None]:
        try:
            ents, rels = await _extract_chunk_kg(
                client,
                doc_obj.title,
                win_obj["section_title"],
                win_obj["content"],
                schema_categories=induced_schema,
            )
            return doc_obj, win_obj, ents, rels, None
        except Exception as exc:
            return doc_obj, win_obj, [], [], exc

    pending_tasks = [asyncio.create_task(_run_window_job(doc_obj, win_obj)) for doc_obj, win_obj in extraction_jobs]
    completed_windows = 0

    for fut in asyncio.as_completed(pending_tasks):
        doc, win, extracted_entities, extracted_relations, err = await fut
        completed_windows += 1
        doc_completed_windows[doc.id] = doc_completed_windows.get(doc.id, 0) + 1

        if err is not None:
            logger.warning("章节窗口 KG 抽取失败 (doc=%s, section=%s): %s", doc.id, win["section_title"], err)
        else:
            doc_id_str = str(doc.id)
            chunk_ids = list(win.get("chunk_ids") or [])
            primary_chunk_id = chunk_ids[0] if chunk_ids else ""

            local_entity_map: dict[str, KGEntity] = {}
            for ent_data in extracted_entities:
                key = ent_data["name"].casefold()
                ent = entity_by_key.get(key)
                if ent is None:
                    ent = KGEntity(
                        id=uuid.uuid4(),
                        workspace_id=workspace_id,
                        name=ent_data["name"][:160],
                        entity_type=ent_data["entity_type"],
                        description=ent_data["description"],
                        source_doc_ids=[doc_id_str],
                        source_chunk_ids=chunk_ids[:4] if chunk_ids else [],
                        mention_count=1,
                    )
                    db.add(ent)
                    entity_by_key[key] = ent
                    entities_created += 1
                else:
                    ent.mention_count = (ent.mention_count or 1) + 1
                    ent.source_doc_ids = _merge_id_list(ent.source_doc_ids, doc_id_str)
                    if primary_chunk_id:
                        ent.source_chunk_ids = _merge_id_list(ent.source_chunk_ids, primary_chunk_id)
                    if force and ent_data.get("entity_type"):
                        ent.entity_type = ent_data["entity_type"]
                    if ent_data["description"] and len(ent_data["description"]) > len(ent.description or ""):
                        ent.description = ent_data["description"]
                dirty_entities[ent.id] = ent
                local_entity_map[key] = ent

            for rel_data in extracted_relations:
                src_ent = local_entity_map.get(rel_data["source"].casefold()) or entity_by_key.get(
                    rel_data["source"].casefold()
                )
                tgt_ent = local_entity_map.get(rel_data["target"].casefold()) or entity_by_key.get(
                    rel_data["target"].casefold()
                )
                if src_ent is None or tgt_ent is None or src_ent.id == tgt_ent.id:
                    continue
                rel_key = (src_ent.id, tgt_ent.id, rel_data["relation_type"].casefold())
                rel = rel_by_key.get(rel_key)
                if rel is None:
                    rel = KGRelation(
                        id=uuid.uuid4(),
                        workspace_id=workspace_id,
                        source_entity_id=src_ent.id,
                        target_entity_id=tgt_ent.id,
                        relation_type=rel_data["relation_type"],
                        description=rel_data["description"],
                        weight=1.0,
                        source_doc_ids=[doc_id_str],
                        source_chunk_ids=[primary_chunk_id] if primary_chunk_id else [],
                    )
                    db.add(rel)
                    rel_by_key[rel_key] = rel
                    relations_created += 1
                else:
                    rel.weight = float(rel.weight or 1.0) + 1.0
                    rel.source_doc_ids = _merge_id_list(rel.source_doc_ids, doc_id_str)
                    if primary_chunk_id:
                        rel.source_chunk_ids = _merge_id_list(rel.source_chunk_ids, primary_chunk_id)
                    if rel_data["description"] and len(rel_data["description"]) > len(rel.description or ""):
                        rel.description = rel_data["description"]

            await db.commit()

        if doc_completed_windows[doc.id] >= doc_windows_map.get(doc.id, 1):
            processed_docs_count += 1

        status_entry["current_doc_title"] = doc.title
        status_entry["processed_docs"] = min(total_docs, processed_docs_count)
        status_entry["progress"] = round(min(96.0, 5.0 + (completed_windows / total_windows) * 91.0), 1)
        status_entry["entities_created"] = entities_created
        status_entry["relations_created"] = relations_created
        status_entry["updated_at"] = _now_utc()

    # Compute entity embeddings: run inline when an explicit embedding_client was injected (e.g. tests),
    # otherwise fire-and-forget in background so the graph becomes immediately interactive without blocking.
    visible_build_ids = {str(doc.id) for doc in docs}
    entities_needing_vec = [
        ent for ent in dirty_entities.values()
        if ent.embedding is None and set(ent.source_doc_ids or ()) <= visible_build_ids
    ]
    if emb_client.is_configured and entities_needing_vec:
        if embedding_client is not None:
            texts = [f"{e.name} [{e.entity_type}]: {e.description}" for e in entities_needing_vec]
            try:
                vectors = await emb_client.embed_texts(texts, batch_size=32)
                if vectors and len(vectors) == len(entities_needing_vec):
                    for ent, vec in zip(entities_needing_vec, vectors):
                        if vec and len(vec) == 1024:
                            ent.embedding = vec
                    await db.commit()
            except Exception as exc:
                logger.warning("KG 实体向量化失败，保留文本检索回退: %s", exc)
        else:
            entity_ids = [e.id for e in entities_needing_vec]
            prev_embed = _EMBED_TASKS.get(workspace_id)
            if prev_embed is None or prev_embed.done():
                _EMBED_TASKS[workspace_id] = asyncio.create_task(
                    _embed_kg_entities_background(workspace_id, entity_ids)
                )

    if auto_refine and total_docs > 0 and llm_client is None:
        try:
            from .graph_ai import refine_knowledge_graph_with_ai

            status_entry["current_doc_title"] = "正在执行 AI 实体消歧与关系精炼..."
            status_entry["progress"] = 97.5
            status_entry["updated_at"] = _now_utc()
            await refine_knowledge_graph_with_ai(
                db,
                workspace_id,
                project_id=project_id,
                use_llm=True,
                viewer_user_id=viewer_user_id,
                include_unapproved=include_unapproved,
                llm_client=client,
                embedding_client=emb_client,
            )
        except Exception as exc:
            logger.warning("构建后自动 AI 消歧精炼跳过: %s", exc)

    status_entry["status"] = "completed"
    status_entry["progress"] = 100.0
    status_entry["processed_docs"] = total_docs
    status_entry["current_doc_title"] = None
    status_entry["updated_at"] = _now_utc()
    return status_entry


async def _embed_kg_entities_background(workspace_id: uuid.UUID, entity_ids: list[uuid.UUID]) -> None:
    """Non-blocking vectorization of newly created KG entities for hybrid GraphRAG retrieval."""
    if not entity_ids:
        return
    emb_client = get_embedding_client()
    if not emb_client.is_configured:
        return
    try:
        async with SessionLocal() as db:
            entities = list(
                (
                    await db.scalars(
                        select(KGEntity).where(
                            KGEntity.workspace_id == workspace_id,
                            KGEntity.id.in_(entity_ids),
                            KGEntity.embedding.is_(None),
                        )
                    )
                ).all()
            )
            if not entities:
                return
            texts = [f"{e.name} [{e.entity_type}]: {e.description}" for e in entities]
            vectors = await emb_client.embed_texts(texts, batch_size=32)
            if vectors and len(vectors) == len(entities):
                for ent, vec in zip(entities, vectors):
                    if vec and len(vec) == 1024:
                        ent.embedding = vec
                await db.commit()
    except Exception as exc:
        logger.warning("后台 KG 实体向量化跳过 (workspace=%s): %s", workspace_id, exc)
    finally:
        _EMBED_TASKS.pop(workspace_id, None)


async def _run_kg_build_background(
    workspace_id: uuid.UUID,
    doc_id: uuid.UUID | None = None,
    project_id: uuid.UUID | None = None,
    force: bool = False,
    auto_refine: bool = True,
    viewer_user_id: uuid.UUID | None = None,
) -> None:
    try:
        async with SessionLocal() as db:
            await build_workspace_knowledge_graph(
                db,
                workspace_id,
                doc_id=doc_id,
                project_id=project_id,
                force=force,
                auto_refine=auto_refine,
                viewer_user_id=viewer_user_id,
            )
    except Exception as exc:
        logger.exception("后台知识图谱构建失败 (workspace=%s): %s", workspace_id, exc)
        entry = _BUILD_STATUS.setdefault(workspace_id, {"workspace_id": workspace_id})
        entry["status"] = "failed"
        entry["error"] = str(exc)
        entry["updated_at"] = _now_utc()
    finally:
        _BUILD_TASKS.pop(workspace_id, None)


def start_kg_build_task(
    workspace_id: uuid.UUID,
    doc_id: uuid.UUID | None = None,
    project_id: uuid.UUID | None = None,
    force: bool = False,
    auto_refine: bool = True,
    viewer_user_id: uuid.UUID | None = None,
) -> KGBuildStatusOut:
    existing_task = _BUILD_TASKS.get(workspace_id)
    if existing_task is not None and not existing_task.done():
        return get_kg_build_status(workspace_id)

    _BUILD_STATUS[workspace_id] = {
        "workspace_id": workspace_id,
        "status": "running",
        "progress": 0.0,
        "processed_docs": 0,
        "total_docs": 0,
        "entities_created": 0,
        "relations_created": 0,
        "current_doc_title": "正在初始化知识图谱任务...",
        "error": None,
        "updated_at": _now_utc(),
    }
    task = asyncio.create_task(_run_kg_build_background(
        workspace_id,
        doc_id=doc_id,
        project_id=project_id,
        force=force,
        auto_refine=auto_refine,
        viewer_user_id=viewer_user_id,
    ))
    _BUILD_TASKS[workspace_id] = task
    return get_kg_build_status(workspace_id)


def get_kg_build_status(workspace_id: uuid.UUID) -> KGBuildStatusOut:
    entry = _BUILD_STATUS.get(workspace_id)
    if not entry:
        return KGBuildStatusOut(workspace_id=workspace_id, status="idle", progress=0.0)
    return KGBuildStatusOut(**entry)


@dataclass
class _CanonicalKGEntity:
    id: uuid.UUID
    name: str
    entity_type: str
    description: str
    mention_count: int
    source_doc_ids: list[str]
    source_chunk_ids: list[str]
    embedding: Any = None


def _fold_canonical_entities(
    raw_entities: list[KGEntity],
    *,
    source_text_by_doc: dict[str, str] | None = None,
) -> tuple[list[_CanonicalKGEntity], dict[uuid.UUID, uuid.UUID]]:
    """Domain-agnostic Union-Find entity folding:
    1. Sanitizes every entity (with optional source-grounded acronym hallucination guard).
    2. Computes equivalence classes across `Base（ACR）`, bare `Base`, bare `ACR`, and explicit
       description-defined `ACR <-> 中文全称 / English Full Name` links (verified by initialism).
    3. Within each equivalence class, folds Chinese variants + bare acronyms into ONE canonical
       `中文全称（ACR）` node while keeping pure-English multi-word full-name nodes separate for
       cross-lingual bridging, and unifies ontology types via component-level consensus."""
    valid_items: list[tuple[KGEntity, str, str, str]] = []
    for e in raw_entities:
        src_txt: str | None = None
        if source_text_by_doc is not None:
            doc_parts = [source_text_by_doc[str(d)] for d in (e.source_doc_ids or []) if str(d) in source_text_by_doc]
            src_txt = "\n".join(doc_parts) if doc_parts else "\n".join(source_text_by_doc.values())
        cname, etype, desc = sanitize_kg_entity(e.name, e.entity_type, e.description or "", source_text=src_txt)
        if not cname or is_noise_academic_term(cname):
            continue
        valid_items.append((e, cname, etype, desc))

    if not valid_items:
        return [], {}

    n = len(valid_items)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    def _norm_key_local(s: str) -> str:
        return re.sub(r"[\s\-_()（）]+", "", (s or "").casefold())

    def _is_bare_acr(s: str) -> bool:
        st = (s or "").strip()
        return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9\-]{1,7}", st) and sum(1 for ch in st if ch.isupper()) >= 2)

    def _has_cjk_local(s: str) -> bool:
        return any("\u4e00" <= ch <= "\u9fff" for ch in (s or ""))

    # Extract equivalence keys per entity: exact norm name, parenthetical base & acronym, and description pairs
    key_owner: dict[str, int] = {}
    acr_indices: dict[str, list[int]] = {}
    en_full_indices: list[tuple[int, str]] = []

    def _register_key(k: str, idx: int) -> None:
        if not k:
            return
        if k in key_owner:
            _union(key_owner[k], idx)
        else:
            key_owner[k] = idx

    for idx, (_e, cname, _etype, desc) in enumerate(valid_items):
        _register_key(f"exact:{cname.casefold()}", idx)
        m_paren = _ACR_PAREN_RE.match(cname)
        if m_paren:
            base = m_paren.group("base").strip()
            acr = m_paren.group("acr").strip()
            if base:
                _register_key(f"base:{_norm_key_local(base)}", idx)
            if sum(1 for ch in acr if ch.isupper()) >= 2:
                ak = acr.casefold()
                _register_key(f"acr:{ak}", idx)
                acr_indices.setdefault(ak, []).append(idx)
        elif _is_bare_acr(cname):
            ak = cname.casefold()
            _register_key(f"acr:{ak}", idx)
            acr_indices.setdefault(ak, []).append(idx)
            # Parse explicit Chinese/English equivalent inside description of bare acronym
            for pm in _ZH_IN_DESC_PAIR_RE.finditer(desc):
                zh_g = (pm.group("zh1") or pm.group("zh2") or "").strip()
                en_g = (pm.group("en1") or pm.group("en2") or "").strip()
                if zh_g and len(zh_g) >= 2:
                    _register_key(f"base:{_norm_key_local(zh_g)}", idx)
                if en_g and matches_english_initialism(cname, en_g):
                    _register_key(f"en:{_norm_key_local(en_g)}", idx)
        else:
            _register_key(f"base:{_norm_key_local(cname)}", idx)
            if not _has_cjk_local(cname) and " " in cname:
                _register_key(f"en:{_norm_key_local(cname)}", idx)
                en_full_indices.append((idx, cname))

    # Also union English multi-word full names with matching acronym components (indexed by first letter
    # so large KGs stay O(N) instead of O(|en_full| * |acronyms|)).
    acr_by_first: dict[str, list[tuple[str, list[int]]]] = {}
    for ak, idxs in acr_indices.items():
        if ak:
            acr_by_first.setdefault(ak[0], []).append((ak, idxs))
    for idx, en_name in en_full_indices:
        first_ch = en_name[0].lower() if en_name else ""
        for ak, idxs in acr_by_first.get(first_ch, ()):
            if matches_english_initialism(ak, en_name):
                _union(idxs[0], idx)

    # Group indices by Union-Find component
    comp_map: dict[int, list[int]] = {}
    for idx in range(n):
        comp_map.setdefault(_find(idx), []).append(idx)

    merged: list[_CanonicalKGEntity] = []
    id_remap: dict[uuid.UUID, uuid.UUID] = {}

    for comp_indices in comp_map.values():
        # Component-level ontology consensus using combined evidence from all equivalent mentions
        comp_items = [valid_items[i] for i in comp_indices]
        combined_desc = "；".join(d for _, _, _, d in comp_items if d)
        combined_name = " ".join(cn for _, cn, _, _ in comp_items)
        dynamic_types = [
            _clean_dynamic_type_label(et)
            for _, _, et, _ in comp_items
            if _clean_dynamic_type_label(et) and not _is_legacy_fixed_type(et)
        ]
        if dynamic_types:
            # Preserve corpus-induced dynamic categories via weighted majority vote
            consensus_type = Counter(dynamic_types).most_common(1)[0][0]
        else:
            # Legacy 9-type component compatibility
            auth_type = next((_AUTHORITATIVE_KG_DEFS[cn][0] for _, cn, _, _ in comp_items if cn in _AUTHORITATIVE_KG_DEFS), None)
            if auth_type:
                consensus_type = auth_type
            else:
                specific_types = [
                    _infer_universal_entity_type(cn, et, d)
                    for _, cn, et, d in comp_items
                ]
                non_generic = [t for t in specific_types if t != "研究概念/理论"]
                if non_generic:
                    base_pick = max(set(non_generic), key=non_generic.count)
                    consensus_type = _infer_universal_entity_type(combined_name, base_pick, combined_desc)
                else:
                    consensus_type = _infer_universal_entity_type(combined_name, "研究概念/理论", combined_desc)

        # Split component into:
        #   - zh_plus_acr_bucket: all CJK-containing entities + bare acronyms (when CJK exists in this component)
        #   - en_full_bucket: pure-English multi-word full-name entities (kept separate for cross-lingual bridging!)
        has_any_zh = any(_has_cjk_local(cn) for _, cn, _, _ in comp_items)
        zh_bucket: list[tuple[KGEntity, str, str, str]] = []
        en_bucket: list[tuple[KGEntity, str, str, str]] = []
        for item in comp_items:
            _e, cn, _et, _d = item
            if _has_cjk_local(cn):
                zh_bucket.append(item)
            elif _is_bare_acr(cn) and has_any_zh:
                zh_bucket.append(item)
            else:
                en_bucket.append(item)

        def _emit_bucket(bucket: list[tuple[KGEntity, str, str, str]], *, is_zh_bucket: bool) -> None:
            if not bucket:
                return
            # Choose canonical display name
            if is_zh_bucket:
                # Prefer explicit `中文全称（ACR）` > authoritative > longest clean Chinese name + mined acronym
                auth_name = next((cn for _, cn, _, _ in bucket if cn in _AUTHORITATIVE_KG_DEFS), None)
                if auth_name:
                    chosen_name = auth_name
                else:
                    paren_names = [cn for _, cn, _, _ in bucket if _ACR_PAREN_RE.match(cn)]
                    if paren_names:
                        chosen_name = max(paren_names, key=len)
                    else:
                        zh_names = [cn for _, cn, _, _ in bucket if _has_cjk_local(cn)]
                        acrs = [cn for _, cn, _, _ in bucket if _is_bare_acr(cn)]
                        base_zh = max(zh_names, key=len) if zh_names else bucket[0][1]
                        chosen_name = f"{base_zh}（{acrs[0]}）" if (acrs and acrs[0] not in base_zh) else base_zh
            else:
                # Pure English bucket: prefer multi-word full name over bare acronym
                en_multi = [cn for _, cn, _, _ in bucket if " " in cn]
                chosen_name = max(en_multi, key=len) if en_multi else bucket[0][1]

            bucket.sort(
                key=lambda tup: (
                    1 if tup[1] == chosen_name else 0,
                    len(tup[0].source_doc_ids or []),
                    tup[0].mention_count or 1,
                    1 if tup[0].__dict__.get("embedding") is not None else 0,
                ),
                reverse=True,
            )
            primary = bucket[0][0]
            best_desc = bucket[0][3]
            doc_ids: list[str] = []
            chunk_ids: list[str] = []
            seen_docs: set[str] = set()
            seen_chunks: set[str] = set()
            total_mentions = 0
            best_emb = primary.__dict__.get("embedding")
            for m, _cn, _et, m_desc in bucket:
                id_remap[m.id] = primary.id
                total_mentions += int(m.mention_count or 1)
                if len(m_desc) > len(best_desc) and not _HALLUCINATED_DEF_RE.search(m_desc):
                    best_desc = m_desc
                m_emb = m.__dict__.get("embedding")
                if best_emb is None and m_emb is not None:
                    best_emb = m_emb
                for d in m.source_doc_ids or []:
                    ds = str(d)
                    if ds not in seen_docs:
                        seen_docs.add(ds)
                        doc_ids.append(ds)
                for c in m.source_chunk_ids or []:
                    cs = str(c)
                    if cs not in seen_chunks:
                        seen_chunks.add(cs)
                        chunk_ids.append(cs)
            merged.append(
                _CanonicalKGEntity(
                    id=primary.id,
                    name=chosen_name,
                    entity_type=consensus_type,
                    description=best_desc,
                    mention_count=total_mentions,
                    source_doc_ids=doc_ids,
                    source_chunk_ids=chunk_ids,
                    embedding=best_emb,
                )
            )

        _emit_bucket(zh_bucket, is_zh_bucket=True)
        _emit_bucket(en_bucket, is_zh_bucket=False)

    return merged, id_remap


async def get_workspace_knowledge_graph(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    entity_type: str | None = None,
    q: str | None = None,
    max_nodes: int = 120,
    include_noise: bool = False,
    project_id: uuid.UUID | None = None,
    exclude_doc_ids: set[str] | None = None,
    scope_doc_ids: list[uuid.UUID] | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
) -> KnowledgeGraphOut:
    docs = await load_analysis_documents(
        db,
        workspace_id,
        project_id=project_id,
        exclude_doc_ids=exclude_doc_ids,
        scope_doc_ids=scope_doc_ids,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    all_entities, all_relations = await _load_current_graph(
        db, workspace_id, {str(doc.id) for doc in docs}, include_embeddings=False
    )

    # Academic noise filtering happens after source authorization for nodes and edges.
    clean_raw = [e for e in all_entities if include_noise or not is_noise_academic_term(e.name)]
    if not clean_raw and project_id is None and not exclude_doc_ids:
        clean_raw = all_entities

    # Fold synonymous/whitespace-duplicate entities into canonical nodes and remap edges
    clean_entities, id_remap = _fold_canonical_entities(clean_raw)

    doc_ids_set: set[str] = set()
    entity_by_id: dict[uuid.UUID, _CanonicalKGEntity] = {}
    for ent in clean_entities:
        entity_by_id[ent.id] = ent
        for did in ent.source_doc_ids:
            doc_ids_set.add(did)

    # Remap, normalize predicates, and deduplicate parallel edges
    merged_rel_map: dict[tuple[uuid.UUID, uuid.UUID, str], dict[str, Any]] = {}
    for r in all_relations:
        src_id = id_remap.get(r.source_entity_id)
        tgt_id = id_remap.get(r.target_entity_id)
        if not src_id or not tgt_id or src_id == tgt_id:
            continue
        rel_type = normalize_kg_relation_type(r.relation_type)
        key = (src_id, tgt_id, rel_type)
        cur = merged_rel_map.get(key)
        if cur is None:
            merged_rel_map[key] = {
                "id": r.id,
                "source_entity_id": src_id,
                "target_entity_id": tgt_id,
                "relation_type": rel_type,
                "description": (r.description or "").strip(),
                "weight": float(r.weight or 1.0),
                "source_doc_ids": list(dict.fromkeys(str(x) for x in (r.source_doc_ids or []))),
            }
        else:
            cur["weight"] += float(r.weight or 1.0)
            if len(r.description or "") > len(cur["description"]):
                cur["description"] = (r.description or "").strip()
            for x in r.source_doc_ids or []:
                xs = str(x)
                if xs not in cur["source_doc_ids"]:
                    cur["source_doc_ids"].append(xs)
    canonical_relations = list(merged_rel_map.values())

    filtered_entities = list(clean_entities)
    if entity_type and entity_type.strip():
        et = entity_type.strip()
        filtered_entities = [e for e in filtered_entities if e.entity_type == et]
    if q and q.strip():
        needle = q.strip().casefold()
        filtered_entities = [
            e
            for e in filtered_entities
            if needle in (e.name or "").casefold() or needle in (e.description or "").casefold()
        ]

    # 2. Pre-score clean entities by explicit relation degree + mention frequency + doc coverage,
    #    and select the top connected core backbone (default <= 120 nodes) so massive corpora stay crisp & connected.
    cand_ids = {e.id for e in filtered_entities}
    deg_counter: dict[uuid.UUID, int] = {e.id: 0 for e in filtered_entities}
    for r in canonical_relations:
        s_id, t_id = r["source_entity_id"], r["target_entity_id"]
        if s_id in cand_ids and t_id in cand_ids and s_id != t_id:
            deg_counter[s_id] = deg_counter.get(s_id, 0) + 1
            deg_counter[t_id] = deg_counter.get(t_id, 0) + 1

    # Also compute chunk co-occurrence signal for ranking
    chunk_members: dict[str, list[uuid.UUID]] = {}
    for e in filtered_entities:
        for cid in (e.source_chunk_ids or [])[:8]:
            chunk_members.setdefault(str(cid), []).append(e.id)

    effective_max = max(20, min(300, int(max_nodes)))
    if len(filtered_entities) > effective_max and not (q and q.strip()):
        multi_doc_corpus = len(docs) >= 10

        def _backbone_score(ent: _CanonicalKGEntity) -> tuple[int, float]:
            deg = deg_counter.get(ent.id, 0)
            mentions = ent.mention_count or 1
            docs_cov = len(ent.source_doc_ids or [])
            has_conn = 1 if deg > 0 else 0
            # Mildly penalize isolated single-doc off-topic entities in large multi-doc workspaces
            single_doc_factor = 0.45 if (multi_doc_corpus and docs_cov <= 1) else 1.0
            return (has_conn, (deg * 2.5 + math.log1p(mentions) * 2.0 + docs_cov * 3.0) * single_doc_factor)

        filtered_entities.sort(key=_backbone_score, reverse=True)
        filtered_entities = filtered_entities[:effective_max]

    node_ids = {e.id for e in filtered_entities}
    id_by_str = {str(e.id): e for e in filtered_entities}

    # Explicit LLM-extracted relations within the selected core backbone
    filtered_edges = [
        r
        for r in canonical_relations
        if r["source_entity_id"] in node_ids and r["target_entity_id"] in node_ids and r["source_entity_id"] != r["target_entity_id"]
    ]
    existing_undirected: set[tuple[str, str]] = set()
    for r in filtered_edges:
        u, v = str(r["source_entity_id"]), str(r["target_entity_id"])
        existing_undirected.add((u, v) if u < v else (v, u))

    edges: list[KGEdgeOut] = [
        KGEdgeOut(
            id=r["id"],
            source_entity_id=r["source_entity_id"],
            target_entity_id=r["target_entity_id"],
            source_name=entity_by_id[r["source_entity_id"]].name if r["source_entity_id"] in entity_by_id else "",
            target_name=entity_by_id[r["target_entity_id"]].name if r["target_entity_id"] in entity_by_id else "",
            relation_type=r["relation_type"],
            description=r["description"],
            weight=round(float(r["weight"]), 2),
            source_doc_ids=r["source_doc_ids"][:10],
        )
        for r in filtered_edges
    ]

    # 3. Synthesize scientific Cross-Language Semantic Bridges (ZH <-> EN, keeping nodes separate!)
    # Fetch 1024-dim embeddings ONLY for the <=120 selected core nodes instead of all 4,000+ workspace entities!
    embeddings_map: dict[str, list[float]] = {}
    selected_entity_uuids = [e.id for e in filtered_entities]
    if selected_entity_uuids:
        emb_rows = (
            await db.execute(
                select(KGEntity.id, KGEntity.embedding).where(
                    KGEntity.id.in_(selected_entity_uuids),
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
                    embeddings_map[str(eid)] = vec
            except TypeError:
                pass

    bilingual_bridges = await asyncio.to_thread(
        find_bilingual_bridge_pairs,
        [str(e.id) for e in filtered_entities],
        {str(e.id): e.name for e in filtered_entities},
        embeddings_map,
        0.76,
        {str(e.id): e.description or "" for e in filtered_entities},
    )
    for u_str, v_str, bw in bilingual_bridges:
        pair = (u_str, v_str) if u_str < v_str else (v_str, u_str)
        if pair in existing_undirected:
            continue
        existing_undirected.add(pair)
        eu = id_by_str[u_str]
        ev = id_by_str[v_str]
        edges.append(
            KGEdgeOut(
                id=uuid.uuid5(uuid.NAMESPACE_DNS, f"kg-bridge:{pair[0]}:{pair[1]}"),
                source_entity_id=eu.id,
                target_entity_id=ev.id,
                source_name=eu.name,
                target_name=ev.name,
                relation_type="跨语言语义桥接",
                description="基于双语学术术语对齐与多语种向量相似度自动建立的跨语言关联",
                weight=round(float(bw), 3),
                source_doc_ids=list(dict.fromkeys([*(str(x) for x in (eu.source_doc_ids or [])), *(str(x) for x in (ev.source_doc_ids or []))]))[:6],
            )
        )

    # 4. Synthesize chunk co-occurrence edges to weave disconnected islands into a coherent research network
    co_pair_counts: dict[tuple[str, str], int] = {}
    for cid, members in chunk_members.items():
        active = [str(mid) for mid in members if mid in node_ids]
        if len(active) < 2:
            continue
        uniq = sorted(set(active))[:14]
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                pair = (uniq[i], uniq[j])
                co_pair_counts[pair] = co_pair_counts.get(pair, 0) + 1

    # Add strongest chunk co-occurrence links (capped so graph stays airy and structured)
    co_candidates = [
        (pair, cnt)
        for pair, cnt in co_pair_counts.items()
        if pair not in existing_undirected and cnt >= 1
    ]
    co_candidates.sort(key=lambda item: item[1], reverse=True)
    added_co_per_node: dict[str, int] = {}
    max_co_edges = max(40, len(filtered_entities) * 2)
    added_co_total = 0
    for (u_str, v_str), cnt in co_candidates:
        if added_co_total >= max_co_edges:
            break
        # Require cnt >= 2 for already well-connected pairs; allow cnt == 1 to rescue degree-0/1 nodes
        if cnt < 2 and added_co_per_node.get(u_str, 0) >= 2 and added_co_per_node.get(v_str, 0) >= 2:
            continue
        if added_co_per_node.get(u_str, 0) >= 4 or added_co_per_node.get(v_str, 0) >= 4:
            continue
        existing_undirected.add((u_str, v_str))
        added_co_per_node[u_str] = added_co_per_node.get(u_str, 0) + 1
        added_co_per_node[v_str] = added_co_per_node.get(v_str, 0) + 1
        added_co_total += 1
        eu = id_by_str[u_str]
        ev = id_by_str[v_str]
        edges.append(
            KGEdgeOut(
                id=uuid.uuid5(uuid.NAMESPACE_DNS, f"kg-co:{u_str}:{v_str}"),
                source_entity_id=eu.id,
                target_entity_id=ev.id,
                source_name=eu.name,
                target_name=ev.name,
                relation_type="共现关联",
                description=f"在 {cnt} 个文献段落窗口中共现",
                weight=round(0.8 + cnt * 0.6, 2),
                source_doc_ids=list(dict.fromkeys([*(str(x) for x in (eu.source_doc_ids or [])), *(str(x) for x in (ev.source_doc_ids or []))]))[:6],
            )
        )

    # 5. Drop residual isolated singletons (degree == 0) and tiny single-doc off-topic islands in large corpora
    connected_node_strs: set[str] = set()
    for edge in edges:
        connected_node_strs.add(str(edge.source_entity_id))
        connected_node_strs.add(str(edge.target_entity_id))
    if len(connected_node_strs) >= 8 and not (q and q.strip()):
        filtered_entities = [e for e in filtered_entities if str(e.id) in connected_node_strs]

    if len(docs) >= 10 and len(filtered_entities) >= 30 and not (q and q.strip()):
        import networkx as nx

        tmp_g = nx.Graph()
        for e in filtered_entities:
            tmp_g.add_node(str(e.id))
        for edge in edges:
            tmp_g.add_edge(str(edge.source_entity_id), str(edge.target_entity_id))
        comps = sorted(nx.connected_components(tmp_g), key=len, reverse=True)
        if comps and len(comps[0]) >= 25:
            kept_comp_nodes: set[str] = set(comps[0])
            ent_str_map = {str(e.id): e for e in filtered_entities}
            for comp in comps[1:]:
                comp_docs = {d for nid in comp if nid in ent_str_map for d in ent_str_map[nid].source_doc_ids}
                # Keep secondary components only if they span >= 2 documents or >= 8 entities
                if len(comp_docs) >= 2 or len(comp) >= 8:
                    kept_comp_nodes.update(comp)
            filtered_entities = [e for e in filtered_entities if str(e.id) in kept_comp_nodes]
            edges = [
                ed for ed in edges
                if str(ed.source_entity_id) in kept_comp_nodes and str(ed.target_entity_id) in kept_comp_nodes
            ]

    # 6. Run VOSviewer/GraphRAG-style macro Louvain community detection off the main event loop
    analytics = await asyncio.to_thread(
        compute_network_analytics,
        [str(e.id) for e in filtered_entities],
        {str(e.id): e.name for e in filtered_entities},
        {str(e.id): e.entity_type for e in filtered_entities},
        {str(e.id): float(e.mention_count or 1) for e in filtered_entities},
        [
            (str(r.source_entity_id), str(r.target_entity_id), float(r.weight or 1.0))
            for r in edges
        ],
        7,
    )

    # Populate Dunning LLR labels on KG communities & compute exact type_counts over displayed nodes
    node_chunk_map: dict[str, set[str]] = {
        str(e.id): set(e.source_chunk_ids or e.source_doc_ids or [str(e.id)])
        for e in filtered_entities
    }
    all_unit_ids: set[str] = set().union(*node_chunk_map.values()) if node_chunk_map else set()
    node_label_map: dict[str, str] = {str(e.id): e.name for e in filtered_entities}
    comm_members: dict[int, list[str]] = {}
    comm_units: dict[int, set[str]] = {}
    for e in filtered_entities:
        cid_num = analytics.node_metrics[str(e.id)]["community_id"]
        comm_members.setdefault(cid_num, []).append(str(e.id))
        comm_units.setdefault(cid_num, set()).update(node_chunk_map[str(e.id)])

    enriched_communities: list[KGCommunityOut] = []
    llr_label_map: dict[int, str] = {}
    for comm in analytics.communities:
        llr_ranked = rank_cluster_llr_terms(
            cluster_unit_ids=comm_units.get(comm.id, set()),
            all_unit_ids=all_unit_ids,
            term_units_map=node_chunk_map,
            term_labels=node_label_map,
            candidate_keys=comm_members.get(comm.id, []),
            top_k=6,
        )
        top_llr_name = llr_ranked[0].term if llr_ranked else (comm.hub_entity or comm.label)
        llr_lbl = f"#{comm.id} {top_llr_name}"
        llr_label_map[comm.id] = llr_lbl
        enriched_communities.append(
            KGCommunityOut(
                id=comm.id,
                label=comm.label,
                size=comm.size,
                hub_entity=comm.hub_entity,
                dominant_type=comm.dominant_type,
                top_entities=comm.top_entities,
                llr_label=llr_lbl,
                top_llr_terms=[LLRTermOut(term=s.term, llr=s.llr, p_value=s.p_value) for s in llr_ranked],
            )
        )

    type_counts: dict[str, int] = {}
    for e in filtered_entities:
        type_counts[e.entity_type] = type_counts.get(e.entity_type, 0) + 1

    nodes = [
        KGNodeOut(
            id=e.id,
            name=e.name,
            entity_type=e.entity_type,
            description=e.description or "",
            mention_count=e.mention_count or 1,
            source_doc_ids=[str(x) for x in (e.source_doc_ids or [])],
            source_chunk_ids=[str(x) for x in (e.source_chunk_ids or [])],
            degree=analytics.node_metrics[str(e.id)]["degree"],
            weighted_degree=analytics.node_metrics[str(e.id)]["weighted_degree"],
            pagerank=analytics.node_metrics[str(e.id)]["pagerank"],
            betweenness=analytics.node_metrics[str(e.id)]["betweenness"],
            k_core=analytics.node_metrics[str(e.id)]["k_core"],
            community_id=analytics.node_metrics[str(e.id)]["community_id"],
            community_label=llr_label_map.get(
                analytics.node_metrics[str(e.id)]["community_id"],
                analytics.node_metrics[str(e.id)]["community_label"],
            ),
            tier=analytics.node_metrics[str(e.id)]["tier"],
        )
        for e in filtered_entities
    ]

    return KnowledgeGraphOut(
        nodes=nodes,
        edges=edges,
        communities=enriched_communities,
        stats=KGStatsOut(
            entity_count=len(nodes),
            relation_count=len(edges),
            type_counts=type_counts,
            doc_coverage=len(doc_ids_set),
            total_docs=len(docs),
            uncovered_docs=max(0, len(docs) - len(doc_ids_set)),
            community_count=analytics.community_count,
            modularity_q=analytics.modularity_q,
            density=analytics.density,
            avg_clustering=analytics.avg_clustering,
        ),
    )


def score_kg_entities_lexically(
    query: str,
    entities: list[Any],
    *,
    top_k: int = 8,
    exclude_ids: set[Any] | None = None,
) -> list[tuple[Any, float]]:
    """Bilingual lexical scoring for KG entities using CJK n-grams + folded ASCII tokens + IDF weighting."""
    cleaned = (query or "").strip()
    if not cleaned or not entities:
        return []
    q_lower = cleaned.casefold()
    q_terms = tokenize_bilingual(cleaned, for_query=True)
    if not q_terms:
        q_terms = [t for t in re.split(r"[\s,，。；;、]+", q_lower) if len(t) >= 2]
    q_term_set = set(q_terms)
    skip = exclude_ids or set()

    # Compute IDF weights over entity haystacks so rare distinguishing terms beat ubiquitous boilerplate
    n_ents = max(1, len(entities))
    df: dict[str, int] = {}
    hay_cache: list[tuple[Any, str, str]] = []
    for ent in entities:
        eid = getattr(ent, "id", None)
        if eid in skip:
            continue
        name_low = (getattr(ent, "name", "") or "").casefold()
        desc_low = (getattr(ent, "description", "") or "").casefold()
        hay = f"{name_low} {desc_low}"
        hay_cache.append((ent, name_low, desc_low))
        for tok in q_term_set:
            if tok in hay:
                df[tok] = df.get(tok, 0) + 1

    scored: list[tuple[Any, float]] = []
    for ent, name_low, desc_low in hay_cache:
        score = 0.0
        if name_low and name_low in q_lower:
            score += 4.5 + min(2.0, len(name_low) * 0.25)
        for tok in q_term_set:
            idf = math.log((n_ents + 1.5) / (df.get(tok, 0) + 0.5)) + 0.5
            if tok in name_low:
                score += 1.6 * idf
            elif tok in desc_low:
                score += 0.85 * idf
        if score > 0.0:
            scored.append((ent, score))

    scored.sort(
        key=lambda pair: (pair[1], getattr(pair[0], "mention_count", 1) or 1),
        reverse=True,
    )
    return scored[:top_k]


async def query_knowledge_graph_context(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    query: str,
    query_vector: list[float] | None = None,
    top_k: int = 8,
    embedding_client: EmbeddingClient | None = None,
    *,
    scope_doc_ids: list[uuid.UUID] | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
) -> dict[str, Any]:
    cleaned = (query or "").strip()
    if not cleaned:
        return {"entities": [], "relations": [], "summary_text": ""}

    docs = await load_analysis_documents(
        db,
        workspace_id,
        scope_doc_ids=scope_doc_ids,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    entities, relations = await _load_current_graph(db, workspace_id, {str(doc.id) for doc in docs})
    entities = [e for e in entities if not is_noise_academic_term(e.name)]
    if not entities:
        return {"entities": [], "relations": [], "summary_text": ""}

    ent_by_id = {e.id: e for e in entities}

    emb_client = embedding_client or get_embedding_client()
    q_vec = query_vector
    if q_vec is None and emb_client.is_configured:
        has_any_emb = await db.scalar(
            select(KGEntity.id)
            .where(KGEntity.id.in_(ent_by_id), KGEntity.embedding.is_not(None))
            .limit(1)
        )
        if has_any_emb is not None:
            try:
                vecs = await emb_client.embed_texts([cleaned])
                if vecs and vecs[0]:
                    q_vec = vecs[0]
            except Exception as exc:
                logger.debug("KG 查询向量化跳过: %s", exc)

    scored_entities: list[tuple[Any, float]] = []
    if q_vec is not None and len(q_vec) == 1024:
        used_pgvector = False
        try:
            bind = db.get_bind()
            if bind is not None and bind.dialect.name == "postgresql" and hasattr(KGEntity.embedding, "cosine_distance"):
                dist_col = KGEntity.embedding.cosine_distance(q_vec).label("dist")
                vec_rows = (
                    await db.execute(
                        select(KGEntity.id, dist_col)
                        .where(KGEntity.id.in_(ent_by_id), KGEntity.embedding.is_not(None))
                        .order_by(dist_col.asc())
                        .limit(top_k)
                    )
                ).all()
                scored_entities = [
                    (ent_by_id[eid], max(0.0, 1.0 - float(dist)))
                    for eid, dist in vec_rows
                    if eid in ent_by_id and dist is not None and (1.0 - float(dist)) > 0.25
                ]
                used_pgvector = True
        except Exception:
            used_pgvector = False

        if not used_pgvector:
            emb_rows = (
                await db.execute(
                    select(KGEntity.id, KGEntity.embedding).where(
                        KGEntity.id.in_(ent_by_id), KGEntity.embedding.is_not(None)
                    )
                )
            ).all()
            for eid, emb in emb_rows:
                if eid not in ent_by_id:
                    continue
                sim = _cosine_sim(q_vec, emb)
                if sim > 0.25:
                    scored_entities.append((ent_by_id[eid], sim))
            scored_entities.sort(key=lambda pair: pair[1], reverse=True)
            scored_entities = scored_entities[:top_k]

    # Lexical fallback / supplement if vector search yielded too few hits
    if len(scored_entities) < top_k:
        seen_ids = {ent.id for ent, _ in scored_entities}
        lex_hits = score_kg_entities_lexically(
            cleaned,
            entities,
            top_k=max(0, top_k - len(scored_entities)),
            exclude_ids=seen_ids,
        )
        scored_entities.extend(lex_hits)

    if not scored_entities:
        return {"entities": [], "relations": [], "summary_text": ""}

    # Deduplicate seed entities by canonical name so FATO/TLOF never appear 3 times in one GraphRAG block
    is_aviation_q = bool(_AVIATION_QUERY_RE.search(cleaned))
    seed_entities: list[KGEntity] = []
    seen_canon_names: set[str] = set()
    seed_score_map: dict[uuid.UUID, float] = {}
    for ent, sc in scored_entities:
        cname, _, desc_s = sanitize_kg_entity(ent.name, ent.entity_type, ent.description or "")
        if is_aviation_q and _CONSTRUCTION_SCAFFOLD_RE.search(f"{cname} {desc_s}"):
            continue
        ck = cname.casefold()
        if ck in seen_canon_names:
            continue
        seen_canon_names.add(ck)
        seed_entities.append(ent)
        seed_score_map[ent.id] = float(sc)
        if len(seed_entities) >= top_k:
            break
    seed_ids = {ent.id for ent in seed_entities}

    # Expand through the authorized relation set, ranking by QUERY RELEVANCE instead of arbitrary hub order
    all_ent_by_id: dict[uuid.UUID, KGEntity] = {e.id: e for e in entities}
    q_terms = {t for t in tokenize_bilingual(cleaned, for_query=True) if len(t) >= 2}

    cand_rels = [
        rel for rel in relations if rel.source_entity_id in seed_ids or rel.target_entity_id in seed_ids
    ]

    def _rel_relevance(rel: KGRelation) -> float:
        src_e = all_ent_by_id.get(rel.source_entity_id)
        tgt_e = all_ent_by_id.get(rel.target_entity_id)
        if not src_e or not tgt_e:
            return -1.0
        both_seed = 3.5 if (rel.source_entity_id in seed_ids and rel.target_entity_id in seed_ids) else 0.0
        hay = f"{src_e.name} {tgt_e.name} {rel.relation_type} {rel.description or ''}".casefold()
        term_hits = sum(1 for t in q_terms if t in hay)
        seed_boost = max(seed_score_map.get(rel.source_entity_id, 0.0), seed_score_map.get(rel.target_entity_id, 0.0))
        return both_seed + term_hits * 1.8 + min(2.0, float(rel.weight or 1.0) * 0.4) + seed_boost

    scored_rels = sorted(cand_rels, key=_rel_relevance, reverse=True)
    # Deduplicate canonical (src_name, tgt_name) pairs and normalize predicates
    relation_dicts: list[dict[str, Any]] = []
    seen_rel_pairs: set[tuple[str, str]] = set()
    for rel in scored_rels:
        src_e = all_ent_by_id.get(rel.source_entity_id)
        tgt_e = all_ent_by_id.get(rel.target_entity_id)
        if not src_e or not tgt_e:
            continue
        s_name, _, s_desc = sanitize_kg_entity(src_e.name, src_e.entity_type, src_e.description or "")
        t_name, _, t_desc = sanitize_kg_entity(tgt_e.name, tgt_e.entity_type, tgt_e.description or "")
        if not s_name or not t_name or s_name.casefold() == t_name.casefold():
            continue
        if is_aviation_q and _CONSTRUCTION_SCAFFOLD_RE.search(f"{s_name} {t_name} {s_desc} {t_desc} {rel.description or ''}"):
            continue
        pair_key = (s_name.casefold(), t_name.casefold())
        if pair_key in seen_rel_pairs:
            continue
        # Drop completely irrelevant 1-hop hub neighbors when we already have query-relevant relations
        if q_terms and not (rel.source_entity_id in seed_ids and rel.target_entity_id in seed_ids):
            hay = f"{s_name} {t_name} {rel.relation_type} {rel.description or ''}".casefold()
            if not any(t in hay for t in q_terms) and len(relation_dicts) >= 4:
                continue
        seen_rel_pairs.add(pair_key)
        relation_dicts.append(
            {
                "id": str(rel.id),
                "source": s_name,
                "target": t_name,
                "relation_type": normalize_kg_relation_type(rel.relation_type),
                "description": (rel.description or "").strip(),
                "weight": float(rel.weight or 1.0),
            }
        )
        if len(relation_dicts) >= 12:
            break

    entity_dicts: list[dict[str, Any]] = []
    for ent in seed_entities:
        cname, etype, desc = sanitize_kg_entity(ent.name, ent.entity_type, ent.description or "")
        entity_dicts.append(
            {
                "id": str(ent.id),
                "name": cname,
                "entity_type": etype,
                "description": desc,
                "mention_count": ent.mention_count or 1,
                "source_doc_ids": [str(x) for x in (ent.source_doc_ids or [])],
            }
        )

    # Build clean, sentence-complete summary_text (never truncated mid-word)
    summary_lines: list[str] = []
    total_chars = 0
    max_summary_chars = 1100
    if entity_dicts:
        header = "【命中的科研知识图谱实体】"
        summary_lines.append(header)
        total_chars += len(header) + 1
        for ed in entity_dicts[:6]:
            desc_clean = (ed["description"] or "").strip()
            if len(desc_clean) > 68:
                desc_clean = desc_clean[:68].rstrip(" ，,;；、") + "。"
            desc_part = f"：{desc_clean}" if desc_clean else ""
            line = f"- {ed['name']}（{ed['entity_type']}）{desc_part}"
            if total_chars + len(line) + 1 > max_summary_chars:
                break
            summary_lines.append(line)
            total_chars += len(line) + 1
    if relation_dicts and total_chars < max_summary_chars - 60:
        header = "【关联图谱关系路径】"
        summary_lines.append(header)
        total_chars += len(header) + 1
        for rd in relation_dicts[:10]:
            desc_clean = (rd["description"] or "").strip()
            if len(desc_clean) > 54:
                desc_clean = desc_clean[:54].rstrip(" ，,;；、") + "。"
            desc_part = f"（{desc_clean}）" if desc_clean else ""
            line = f"- {rd['source']} --[{rd['relation_type']}]--> {rd['target']}{desc_part}"
            if total_chars + len(line) + 1 > max_summary_chars:
                break
            summary_lines.append(line)
            total_chars += len(line) + 1

    return {
        "entities": entity_dicts,
        "relations": relation_dicts,
        "summary_text": "\n".join(summary_lines),
    }
