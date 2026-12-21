from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_YEAR_EXTRACT_RE = re.compile(r"(?<!\d)(19[89]\d|20[0-3]\d)(?!\d)")


@dataclass(frozen=True)
class LLRTermScore:
    term: str
    key: str
    llr: float
    p_value: float
    in_cluster_count: int
    out_cluster_count: int


def infer_document_year(
    explicit_year: int | None,
    title: str | None = None,
    source_filename: str | None = None,
) -> int | None:
    """Resolve publication year from explicit metadata, falling back to title/filename year token."""
    if isinstance(explicit_year, int) and 1950 <= explicit_year <= 2035:
        return explicit_year
    for text in (title or "", source_filename or ""):
        matches = _YEAR_EXTRACT_RE.findall(text)
        if matches:
            # Prefer the latest plausible year token in title/filename (e.g., 2024 in "DB 43/T 2511-2022" or "2025年")
            years = [int(y) for y in matches if 1980 <= int(y) <= 2035]
            if years:
                return max(years)
    return None


def _x_log_x(x: float) -> float:
    return x * math.log(x) if x > 0.0 else 0.0


def compute_dunning_llr(k11: int, k12: int, k21: int, k22: int) -> tuple[float, float]:
    """Exact Dunning (1993) Log-Likelihood Ratio (G^2) and chi-square (df=1) p-value.

    Contingency table:
      k11: term present in target cluster
      k12: term present outside target cluster
      k21: term absent in target cluster
      k22: term absent outside target cluster

    Returns (g2_score, p_value). Only returns positive G^2 when the term is
    positively enriched inside the target cluster (CiteSpace convention).
    """
    n = k11 + k12 + k21 + k22
    if n <= 0 or k11 <= 0:
        return 0.0, 1.0
    row1 = k11 + k12  # term total
    col1 = k11 + k21  # cluster total
    if row1 <= 0 or col1 <= 0 or col1 >= n:
        return 0.0, 1.0

    # Enforce positive enrichment: P(term | in cluster) > P(term | overall)
    if (k11 / col1) <= (row1 / n):
        return 0.0, 1.0

    row2 = k21 + k22
    col2 = k12 + k22
    # Standard equivalent Shannon-entropy formulation of 2 * sum(O * ln(O / E))
    g2 = 2.0 * (
        _x_log_x(k11)
        + _x_log_x(k12)
        + _x_log_x(k21)
        + _x_log_x(k22)
        + _x_log_x(n)
        - _x_log_x(row1)
        - _x_log_x(row2)
        - _x_log_x(col1)
        - _x_log_x(col2)
    )
    g2 = max(0.0, g2)
    # Exact survival function of chi^2(df=1): P(X >= g2) = erfc(sqrt(g2 / 2))
    p_val = math.erfc(math.sqrt(g2 / 2.0))
    return round(g2, 3), round(p_val, 6)


def rank_cluster_llr_terms(
    cluster_unit_ids: set[str],
    all_unit_ids: set[str],
    term_units_map: Mapping[str, set[str]],
    term_labels: Mapping[str, str],
    candidate_keys: Sequence[str] | None = None,
    top_k: int = 8,
) -> list[LLRTermScore]:
    """Compute CiteSpace LLR (Log-Likelihood Ratio) top descriptive terms for one cluster."""
    total_units = len(all_unit_ids)
    in_total = len(cluster_unit_ids & all_unit_ids)
    if total_units < 2 or in_total <= 0 or in_total >= total_units:
        return []

    out_total = total_units - in_total
    keys = list(candidate_keys) if candidate_keys is not None else list(term_units_map.keys())
    scored: list[LLRTermScore] = []

    for key in keys:
        u_set = term_units_map.get(key)
        if not u_set:
            continue
        k11 = len(u_set & cluster_unit_ids)
        if k11 <= 0:
            continue
        k12 = len((u_set & all_unit_ids) - cluster_unit_ids)
        k21 = max(0, in_total - k11)
        k22 = max(0, out_total - k12)
        g2, p_val = compute_dunning_llr(k11, k12, k21, k22)
        if g2 <= 0.0:
            continue
        scored.append(
            LLRTermScore(
                term=term_labels.get(key, key),
                key=key,
                llr=g2,
                p_value=p_val,
                in_cluster_count=k11,
                out_cluster_count=k12,
            )
        )

    scored.sort(key=lambda item: (item.llr, item.in_cluster_count), reverse=True)
    return scored[:top_k]


def compute_weighted_silhouette(
    cluster_to_members: Mapping[int, Sequence[str]],
    term_units_map: Mapping[str, set[str]],
) -> tuple[float, dict[int, float]]:
    """Compute Rousseeuw (1987) / CiteSpace (Chen et al., 2010) Silhouette S per cluster
    and Weighted Mean Silhouette S.

    Follows CiteSpace's network-profile cosine dissimilarity:
      1. Build each term's Salton-normalized co-occurrence profile vector v_u across
         all clustered terms (including unit self-similarity on diagonal).
      2. Define profile cosine distance d(u, v) = 1 - cos(v_u, v_v) in [0, 1].
      3. Apply exact Rousseeuw (1987) s(u) = (b(u) - a(u)) / max(a(u), b(u)).

    Returns (weighted_mean_silhouette, {cluster_id: cluster_silhouette}).
    """
    valid_clusters = {
        cid: list(dict.fromkeys(members))
        for cid, members in cluster_to_members.items()
        if members
    }
    if len(valid_clusters) < 2:
        return 0.0, {cid: 0.0 for cid in valid_clusters}

    all_terms = sorted({m for members in valid_clusters.values() for m in members})
    n_terms = len(all_terms)
    if n_terms < 2:
        return 0.0, {cid: 0.0 for cid in valid_clusters}

    idx_of = {t: i for i, t in enumerate(all_terms)}
    sets_list = [term_units_map.get(t, set()) for t in all_terms]

    # Step 1: Salton Cosine co-occurrence matrix S (n x n) with 1.0 diagonal
    sim_rows: list[list[float]] = [[0.0] * n_terms for _ in range(n_terms)]
    for i in range(n_terms):
        sim_rows[i][i] = 1.0
        si = sets_list[i]
        if not si:
            continue
        len_i = len(si)
        for j in range(i + 1, n_terms):
            sj = sets_list[j]
            if not sj:
                continue
            inter = len(si & sj)
            if inter > 0:
                val = inter / math.sqrt(len_i * len(sj))
                sim_rows[i][j] = val
                sim_rows[j][i] = val

    # Precompute L2 norms of each node's co-occurrence profile vector
    norms = [math.sqrt(sum(v * v for v in row)) or 1.0 for row in sim_rows]
    dist_cache: dict[tuple[int, int], float] = {}

    def profile_dist(i: int, j: int) -> float:
        if i == j:
            return 0.0
        pair = (i, j) if i < j else (j, i)
        cached = dist_cache.get(pair)
        if cached is not None:
            return cached
        ri = sim_rows[i]
        rj = sim_rows[j]
        dot = sum(a * b for a, b in zip(ri, rj, strict=False))
        cos_sim = dot / (norms[i] * norms[j])
        d = max(0.0, min(1.0, 1.0 - cos_sim))
        dist_cache[pair] = d
        return d

    cluster_silhouettes: dict[int, float] = {}
    weighted_sum = 0.0
    total_members = 0

    for cid, members in valid_clusters.items():
        if len(members) <= 1:
            cluster_silhouettes[cid] = 0.0
            total_members += len(members)
            continue

        node_scores: list[float] = []
        for u in members:
            ui = idx_of[u]
            intra_dists = [profile_dist(ui, idx_of[v]) for v in members if v != u]
            a_u = sum(intra_dists) / len(intra_dists) if intra_dists else 0.0

            b_u = 1.0
            found_other = False
            for other_cid, other_members in valid_clusters.items():
                if other_cid == cid:
                    continue
                other_distinct = [v for v in other_members if v != u]
                if not other_distinct:
                    continue
                found_other = True
                mean_d = sum(profile_dist(ui, idx_of[v]) for v in other_distinct) / len(other_distinct)
                if mean_d < b_u:
                    b_u = mean_d

            if not found_other:
                s_u = 0.0
            else:
                denom = max(a_u, b_u)
                s_u = (b_u - a_u) / denom if denom > 1e-12 else 0.0
            node_scores.append(s_u)

        c_sil = sum(node_scores) / len(node_scores) if node_scores else 0.0
        c_sil = round(c_sil, 4)
        cluster_silhouettes[cid] = c_sil
        weighted_sum += c_sil * len(members)
        total_members += len(members)

    weighted_mean = round(weighted_sum / max(1, total_members), 4)
    return weighted_mean, cluster_silhouettes


def format_silhouette_verdict(silhouette: float) -> str:
    if silhouette >= 0.7:
        return "高信度 (S ≥ 0.7)"
    if silhouette >= 0.5:
        return "聚类合理 (S ≥ 0.5)"
    if silhouette > 0.0:
        return "弱聚类 (S < 0.5)"
    return "待优化"
