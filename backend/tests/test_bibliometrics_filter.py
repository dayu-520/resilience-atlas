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


def test_single_doc_english_outlier_cannot_hijack_multidoc_chinese_consensus():
    from app.services.bibliometrics import _extract_candidate_terms_from_corpus

    chunks: list[tuple[str, str, str]] = []
    # 10 Chinese documents sharing core domain themes (modest TF per doc, high DF=10)
    for i in range(10):
        chunks.append(
            (
                f"zh_{i}",
                f"doc_zh_{i}",
                "低空经济推动垂直起降场与无人机起降点规划建设，需重点评估空域安全、噪声防护距离与应急救援通道。",
            )
        )
    # 1 verbose English outlier paper repeating e-commerce terms across 25 chunks (TF=50+, DF=1!)
    for j in range(25):
        chunks.append(
            (
                f"en_{j}",
                "doc_en_outlier",
                "Customer churn prediction using machine learning, XGBoost, and logistic regression improves customer retention in e-commerce.",
            )
        )

    terms, _ = _extract_candidate_terms_from_corpus(
        chunk_records=chunks,
        seed_entities=["customer churn", "XGBoost", "低空经济", "垂直起降场"],
        top_n=12,
        min_freq=2,
    )
    top5_keys = [t["key"] for t in terms[:5]]
    top5_dfs = [t["doc_frequency"] for t in terms[:5]]
    # Top consensus themes MUST come from multi-doc Chinese themes (df >= 2), NEVER the df=1 outlier!
    assert all(df >= 2 for df in top5_dfs), f"Single-doc outlier leaked into top 5: {[(t['term'], t['doc_frequency']) for t in terms[:5]]}"
    assert any("垂直起降场" in k or "低空经济" in k for k in top5_keys)


def test_bilingual_synonym_unification_aggregates_cross_language_doc_consensus():
    from app.services.bibliometrics import _extract_candidate_terms_from_corpus

    chunks = [
        ("c1", "d1", "城市低空交通建设核心在于垂直起降场与无人机的协同运行。"),
        ("c2", "d2", "垂直起降场选址需结合无人机航线与空域容量评估。"),
        ("c3", "d3", "Vertiport network design and UAV routing optimize urban air mobility."),
        ("c4", "d4", "Large-scale vertiport placement supports safe UAV operations."),
    ]
    terms, _ = _extract_candidate_terms_from_corpus(
        chunk_records=chunks,
        seed_entities=["垂直起降场", "vertiport", "无人机", "UAV"],
        top_n=10,
        min_freq=2,
    )
    by_label = {t["term"]: t for t in terms}
    vert_items = [t for t in terms if "垂直起降场" in t["term"]]
    assert len(vert_items) == 1
    assert vert_items[0]["doc_frequency"] == 4
    assert "vertiport" in vert_items[0]["term"].lower()
    # Must NOT duplicate standalone English "vertiport" as a separate competing node
    assert "vertiport" not in {k.casefold() for k in by_label}


def test_luhn_curve_suppresses_both_single_doc_outliers_and_ubiquitous_background():
    from app.services.bibliometrics import _luhn_consensus_specificity

    n_docs = 47
    outlier_df1 = _luhn_consensus_specificity(1, n_docs)
    mid_band_df15 = _luhn_consensus_specificity(15, n_docs)
    mid_band_df22 = _luhn_consensus_specificity(22, n_docs)
    ubiquitous_df44 = _luhn_consensus_specificity(44, n_docs)

    # Luhn's Law: mid-band domain consensus MUST strongly beat BOTH df=1 outliers and df=44/47 boilerplate
    assert mid_band_df15 > outlier_df1 * 10.0
    assert mid_band_df22 > outlier_df1 * 10.0
    assert mid_band_df15 > ubiquitous_df44 * 5.0
    assert mid_band_df22 > ubiquitous_df44 * 5.0


def test_generic_2char_chinese_verbs_and_hypernyms_cannot_hijack_domain_concepts():
    from app.services.bibliometrics import _extract_candidate_terms_from_corpus

    # Simulate a 20-doc corpus where generic boilerplate ("设施/设备/技术/满足/使用/符合/规定/设置")
    # appears in EVERY doc (df=20/20), while true domain concepts recur across 6-12 docs.
    chunks: list[tuple[str, str, str]] = []
    for i in range(20):
        base = "本标准规定相关设施设备与技术要求均应满足使用环境条件并符合现行设置规定，确保人员安全实施。"
        if i < 12:
            domain = " 垂直起降场与最终进近和起飞区（FATO）应配置消防设施、障碍物限制面及电磁环境监测。"
        else:
            domain = " 无人机与电动垂直起降航空器（eVTOL）在低空空域执行应急救援与低空物流运输。"
        chunks.append((f"c{i}", f"d{i}", base + domain))

    terms, _ = _extract_candidate_terms_from_corpus(
        chunk_records=chunks,
        seed_entities=["垂直起降场", "FATO", "消防设施", "电磁环境", "无人机", "eVTOL", "应急救援"],
        top_n=20,
        min_freq=2,
    )
    labels = [t["term"] for t in terms]
    generic_junk = {"设施", "设备", "技术", "满足", "使用", "符合", "规定", "设置", "实施", "环境", "人员"}
    assert generic_junk.isdisjoint(set(labels)), f"Generic 2-char junk leaked into top terms: {generic_junk & set(labels)}"
    # True domain concepts must dominate top 10
    top10_joined = " ".join(labels[:10])
    assert "垂直起降场" in top10_joined
    assert "消防设施" in top10_joined or "应急救援" in top10_joined
    assert "无人机" in top10_joined or "eVTOL" in top10_joined


def test_pure_english_corpus_preserves_domain_phrases_and_filters_generic_unigrams():
    from app.services.bibliometrics import _extract_candidate_terms_from_corpus

    chunks = [
        (
            "c1",
            "e1",
            "How to set urban air mobility vertiport networks with spatial accessibility and machine learning.",
        ),
        (
            "c2",
            "e2",
            "Machine learning and spatial accessibility strongly influence vertiport placement in urban air mobility.",
        ),
        (
            "c3",
            "e3",
            "A wide range of social factors affect vertiport demand allocation and urban air mobility planning.",
        ),
    ]
    terms, _ = _extract_candidate_terms_from_corpus(
        chunk_records=chunks,
        seed_entities=["Vertiport", "Urban Air Mobility", "Machine Learning", "Spatial Accessibility", "how", "set", "influence", "Range", "Social"],
        top_n=15,
        min_freq=2,
    )
    keys = {t["key"] for t in terms}
    assert {"how", "set", "influence", "range", "social"}.isdisjoint(keys), f"Generic English words leaked: {keys}"
    assert "vertiport" in keys
    assert "urban air mobility" in keys
    assert "machine learning" in keys



