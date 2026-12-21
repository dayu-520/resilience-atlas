from __future__ import annotations

import pytest

from app.services.bibliometrics import is_noise_academic_term


@pytest.mark.parametrize(
    "term",
    [
        "T/SDTRB XXXX-2026",
        "T/CCAATB 0062—2024",
        "T/CICC 27007-2025",
        "DB 43/T 2511—2022",
        "DB43/T 1483",
        "MH/T XXXX-2026",
        "MH/T 5065-2023",
        "GB/T 1.1—2020",
        "GB 50009",
        "CCAR-117-R2",
        "表4.2.2",
        "表 4.2.2",
        "表A.1",
        "附表2",
        "图3.1",
        "附录A",
        "Table 2.1",
        "Fig. 3",
        "第十二条",
        "第3章",
        "30 min",
        "12 h",
        "2026年",
        "山东省人民政府规章",
        "通用规范",
        "项目规范",
        "建筑结构荷载规范",
        "法律法规",
        "综合交通运输标准体系（2022年）",
        "国发〔2024〕1号",
    ],
)
def test_noise_academic_terms_are_filtered(term: str):
    assert is_noise_academic_term(term) is True


@pytest.mark.parametrize(
    "term",
    [
        "FATO",
        "TLOF",
        "eVTOL",
        "VCA",
        "ADS-B",
        "低空机站",
        "垂直起降场地",
        "直升机起降点",
        "悬停高度",
        "风向标",
        "民用无人驾驶航空器",
        "管制空域",
        "低空经济基础设施",
        "荷载标准值",
        "频遇值系数",
        "消防疏散通道",
        "无障碍物空间",
        "城市韧性",
        "5G-A",
    ],
)
def test_domain_academic_terms_are_preserved(term: str):
    assert is_noise_academic_term(term) is False


def test_compound_english_phrase_extraction_keeps_customer_churn_intact():
    from app.services.bibliometrics import _extract_candidate_terms_from_corpus

    chunks = [
        (
            "c1",
            "d1",
            "Predicting customer churn in retail e-commerce is crucial for customer retention and customer loyalty.",
        ),
        (
            "c2",
            "d1",
            "Machine learning models such as XGBoost accurately detect customer churn and improve customer retention.",
        ),
        (
            "c3",
            "d2",
            "Customer churn prediction combines topic modelling with customer loyalty features in e-commerce.",
        ),
    ]
    terms, _ = _extract_candidate_terms_from_corpus(
        chunk_records=chunks,
        seed_entities=["customer churn", "customer retention", "XGBoost"],
        top_n=20,
        min_freq=2,
    )
    keys = {t["key"] for t in terms}
    assert "customer churn" in keys
    assert "customer retention" in keys
    assert "customer" not in keys
    assert "churn" not in keys
    assert "loyalty" not in keys
    assert "retention" not in keys


@pytest.mark.parametrize(
    "bad_term",
    [
        "列规定",
        "符合下列规",
        "符合下列规定",
        "条规定",
        "符合现行",
        "现行国家标",
        "现行国家标准",
        "性工程建",
        "条文说",
        "条文说明",
        "圳市",
        "京市",
        "XXXX",
        "xxxx",
        "通用规",
        "建筑设",
        "民用建筑可靠性鉴定标准",
        "水利水电工程结构可靠性设计统一标准",
        "通用航空相关标准",
    ],
)
def test_chopped_regulatory_fragments_and_placeholders_are_filtered(bad_term: str):
    assert is_noise_academic_term(bad_term) is True


def test_chinese_boundary_completeness_blocks_chopped_fragments_even_without_kg_seeds():
    from app.services.bibliometrics import _extract_candidate_terms_from_corpus

    # Deliberately pass seed_entities=[] to prove the pure statistical extractor never emits chopped fragments!
    chunks = [
        (
            "c1",
            "d1",
            "民用无人驾驶航空器起降场应符合下列规定，深圳市的无人机机巢与垂直起降航空器起降区需满足现行国家标准 GB 50016—2014 及 T/SZDKXH XXXX—XXXX。",
        ),
        (
            "c2",
            "d1",
            "民用无人驾驶航空器的最终进近和起飞区（FATO）与防火分区设置应符合下列规定，垂直起降航空器应避开高层建筑屋顶障碍物，详见条文说明。",
        ),
        (
            "c3",
            "d2",
            "深圳市推进无人机机巢布设，民用无人驾驶航空器与垂直起降航空器在最终进近和起飞区运行，建筑防火分区和充电设备均应符合现行国家标准与强制性工程建设规范。",
        ),
        (
            "c4",
            "d2",
            "无人机机巢应靠近消防救援通道，民用无人驾驶航空器起降安全、防火分区划分及充电设备配电均应符合下列规定。",
        ),
        (
            "c5",
            "d3",
            "垂直起降航空器（eVTOL）在最终进近阶段应满足净空要求，民用无人驾驶航空器起降设施的防火分区、消防救援与无人机机巢布局按现行国家标准执行。",
        ),
    ]
    terms, _ = _extract_candidate_terms_from_corpus(
        chunk_records=chunks,
        seed_entities=[],
        top_n=30,
        min_freq=2,
    )
    term_names = {t["term"] for t in terms}

    # Zero chopped / boilerplate / placeholder fragments may survive!
    forbidden = {
        "列规定",
        "符合下列规",
        "符合下列规定",
        "条规定",
        "符合现行",
        "现行国家标",
        "性工程建",
        "条文说",
        "人驾驶航空器",
        "用无人驾驶航",
        "直起降航空器",
        "垂直起降航空",
        "人机机巢",
        "终进近",
        "圳市",
        "防火分",
        "电设备",
        "建筑屋",
        "XXXX",
        "xxxx",
    }
    assert term_names.isdisjoint(forbidden), f"Leaked bad fragments: {term_names & forbidden} (all={term_names})"

    # Genuine complete domain terms must survive intact!
    assert "无人机机巢" in term_names
    assert "防火分区" in term_names
    assert "民用无人驾驶航空器" in term_names or "垂直起降航空器" in term_names

