"""Render exact source cells for direct table lookup requests without asking a model to transcribe values."""
from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from ..schemas import LiteratureCitation
from .evidence import (
    EvidenceBundle,
    EvidenceItem,
    TableCell,
    _doc_ref_matches,
    has_uncertain_table_marker,
    markdown_table_cells,
)
from .query_plan import build_query_plan, wants_measurement, wants_tables

_HEADER = "| 文献 | PDF 页码 | 表号 | 原表行名 | 原表列名 | 单元格原文 | 引用 |\n| --- | --- | --- | --- | --- | --- | --- |"
TABLE_LOOKUP_NOTE = "注：各文献原表行名与单位均按原文列示，未作指标等价折算，请结合原表口径核对。"
_REASONING_RE = re.compile(
    r"解释|是否|为何|原因|分析|总结|推导|差异|区别|判断|计算|条款|说明|(?:建议|推荐)(?!值)|为什么|一致|"
    r"依据是什么|如何|怎么|意义|影响|机制|评价|优缺点|可行|能否|合理性|对比分析|"
    r"\b(?:why|explain|analyze|whether|compare|recommend|suggest|should|evaluate)\b",
    re.IGNORECASE,
)
_DIRECT_LOOKUP_RE = re.compile(
    r"表号|原文|原表|表中|附表|多少|几(?:个|项|米|处|座|架|台|套|组|人|倍|年|天|小时)|"
    r"规定|数值|参数|限值|阈值|标准值|建议值|推荐值|配置|分别|各为|查询|查一下|列出|最[大小高低多少强弱严格]|哪[一个类种项年]|"
    r"\b(?:what(?:'s|\s+is|\s+are|\s+was|\s+were|\s+percent)|which|when|how\s+(?:many|much)|minimum|maximum|"
    r"lowest|highest|largest|smallest|biggest|larger|smaller|peak|"
    r"most\s+popular|difference|average|percentage|percent|sum|more\s+th[ae]n|greater\s+th[ae]n|change|count|number|value|area|limit|list)\b|"
    r"^\s*(?:is|are|was|were)\s+the\b",
    re.IGNORECASE,
)
_VISUAL_COLOR_RE = re.compile(
    r"\b(?:green|red|blue|yellow|orange|purple|pink|brown|grey|gray|black|white)\s+"
    r"(?:bars?|lines?|columns?|sections?|slices?|segments?|curves?)\b",
    re.I,
)
_VISUAL_ONLY_Q_RE = re.compile(
    r"\b(?:how\s+many\s+colors?|which\s+(?:color|line\s+represents)|leftmost|rightmost)\b",
    re.I,
)
_ROW_COUNT_RE = re.compile(r"\bhow\s+many\s+(?:[a-z]+\s+){0,2}(?:items?|bars?|countries|categories|rows?|entries|products?)\b", re.I)
_ORDINAL_RANK_RE = re.compile(
    r"\b(?P<ord>1st|2nd|3rd|4th|5th|first|second|third|fourth|fifth)\s+(?P<dir>most|highest|largest|least|lowest|smallest)\b",
    re.I,
)
_SUPERLATIVE_MIN_RE = re.compile(r"(?:最低|最小|最严格|最少|\b(?:lowest|smallest|minimum|least|smaller)\b)", re.I)
_SUPERLATIVE_MAX_RE = re.compile(r"(?:最高|最大|最多|\b(?:highest|largest|biggest|maximum|most\s+popular|peak|larger)\b)", re.I)
_NOUN_MOD_MINMAX_RE = re.compile(
    r"\b(?:minimum|maximum)\s+(?:lease|wage|tax|capital|balance|payment|deposit|purchase|operating|future|statutory|required|commitment)\b",
    re.I,
)
_PCT_CHANGE_RE = re.compile(
    r"(?:变化率|增幅|降幅|增长率|百分比变化|"
    r"\b(?:percent(?:age)?\s+(?:change|increase|decrease|decline|reduction|drop|fall|rise|gain|growth|higher|lower|more|less)|"
    r"growth\s+rate|rate\s+of\s+growth)\b)",
    re.I,
)
_DIFF_RE = re.compile(
    r"(?:差值|相差|净变化|"
    r"\b(?:difference|net\s+change|change\s+in|how\s+many\s+more|"
    r"increase\s*/\s*\(?decrease\)?|(?:net\s+)?(?:increase|decrease)\s+in|"
    r"how\s+many\s+percentage\s+points?|changed\s+by\s+how\s+many)\b)",
    re.I,
)
_AVG_PER_RE = re.compile(r"\baverage\b.+\bper\b", re.I)
_SIMPLE_AVG_RE = re.compile(r"(?:平均值?|均值|(?<!weighted\s)\b(?:average|mean)\b)", re.I)
_SUM_COMPARE_RE = re.compile(r"\bis\s+the\s+sum\b.+\b(?:more|greater|higher|less|smaller|lower)\s+th[ae]n\b", re.I)
_TOP_BOTTOM_SUM_CMP_RE = re.compile(
    r"\bsum\s+of\s+(?:the\s+)?(?P<dir1>largest|highest|biggest|smallest|lowest)\s+(?P<k1>\d+|one|two|three|four|five)\s+\w+.*?"
    r"(?P<op>more|greater|higher|less|smaller|lower)\s+th[ae]n\s+(?:the\s+)?sum\s+of\s+(?:the\s+)?"
    r"(?P<dir2>largest|highest|biggest|smallest|lowest)\s+(?P<k2>\d+|one|two|three|four|five)",
    re.I,
)
_LARGEST_VS_OTHERS_RE = re.compile(
    r"\bis\s+the\s+(?P<dir>largest|highest|biggest)\s+\w+\s+(?P<op>more|greater|higher|less|smaller|lower)\s+th[ae]n\s+(?:the\s+)?sum\s+of\s+(?:all\s+)?(?:the\s+)?other",
    re.I,
)
_PCT_OF_TOTAL_RE = re.compile(
    r"\b(?:(?:what\s+)?percent(?:age)?\s+(?:of\s+)?(?:the\s+)?(?:total|constitution|proportion|composition|share)|"
    r"what\s+percent(?:age)?\b.*?\b(?:among|of\s+the\s+total))\b",
    re.I,
)
_CUM_RETURN_RE = re.compile(r"\bpercentage\s+cumulative\s+total\s+return\b", re.I)
_REQUIRES_COMPUTATION_RE = re.compile(
    r"(?:差值|相差|净变化|增幅|降幅|增长率|变化率|占比|百分比|比例|平均值?|均值|总和|合计|之和|"
    r"\b(?:percent(?:age)?\s+(?:change|of\s+(?:the\s+)?(?:total|constitution|proportion|composition)|"
    r"constitution|proportion|composition|decline|reduction|drop|fall|rise|gain|increase|decrease|growth|higher|lower|more|less)|"
    r"as\s+a\s+percent(?:age)?\s+of|growth\s+rate|rate\s+of\s+growth|"
    r"difference|net\s+change|change\s+(?:in|from|between)|changed\s+by|"
    r"increase\s*/\s*\(?decrease\)?|(?:net\s+)?(?:increase|decrease)\s+in|percentage\s+points?|"
    r"decline|reduction|ratio|average|mean|sum|total\s+value|more\s+th[ae]n|greater\s+th[ae]n|less\s+th[ae]n|"
    r"higher\s+th[ae]n|lower\s+th[ae]n|higher|lower|larger|smaller|sharpest|same\s+percentage|"
    r"how\s+many\s+(?:more|less|fewer|square|feet|dollars|millions|thousands|percent|percentage))\b|"
    r"^\s*(?:is|are|was|were|does|do|did)\b)",
    re.I,
)
_PAREN_NEG_CELL_RE = re.compile(
    r"^\s*(?:[$€£¥￥]\s*)?\(\s*(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*%?\s*\)\s*$"
)
_NUM_PARSE_RE = re.compile(r"[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)")
_ORD_MAP = {
    "1st": 1, "first": 1, "2nd": 2, "second": 2, "3rd": 3, "third": 3,
    "4th": 4, "fourth": 4, "5th": 5, "fifth": 5,
}
_SMALL_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_TOTAL_AXIS_RE = re.compile(r"(?:^|\s)(?:total|合计|总计)(?:\s|$)", re.I)


def _parse_cell_decimal(raw: str) -> Decimal | None:
    text = (raw or "").replace("−", "-").strip()
    if not text:
        return None
    # Accounting parenthesized negative convention: `(42.7)` / `$(114)` -> `-42.7` / `-114`
    m_paren = _PAREN_NEG_CELL_RE.match(text)
    if m_paren:
        try:
            return -Decimal(m_paren.group("num").replace(",", ""))
        except InvalidOperation:
            return None
    m = _NUM_PARSE_RE.search(text)
    if not m:
        return None
    try:
        return Decimal(m.group(0).replace(",", ""))
    except InvalidOperation:
        return None


def _fmt_decimal(val: Decimal) -> str:
    norm = val.normalize()
    text = format(norm, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _parse_small_int(tok: str) -> int:
    t = tok.strip().lower()
    return int(t) if t.isdigit() else _SMALL_NUM_WORDS.get(t, 0)


def _deterministic_table_summary(
    question: str,
    ordered: list[tuple[str, EvidenceItem]],
) -> str | None:
    """Compute a 100% deterministic, zero-hallucination answer line from verified table cells when unambiguous."""
    items = [item for _, item in ordered]
    if not items:
        return None
    cit_idx = items[0].citation_index
    q_low = question.casefold()

    # 1. Row count query (e.g. 'How many food item is shown in the bar graph?' / 'How many bars are shown?')
    if _ROW_COUNT_RE.search(question) and not _VISUAL_ONLY_Q_RE.search(question):
        uniq_rows = list(dict.fromkeys(it.row for it in items if it.row))
        if uniq_rows:
            return f"根据原表逐行统计，共 **{len(uniq_rows)}** 项 [{cit_idx}]。"

    # 2. Boolean sum of top-k vs bottom-m bars (e.g. 'Is the sum of largest two bars greater than sum of smallest 3 bars?')
    m_tb = _TOP_BOTTOM_SUM_CMP_RE.search(question)
    if m_tb:
        k1 = _parse_small_int(m_tb.group("k1"))
        k2 = _parse_small_int(m_tb.group("k2"))
        want_more = m_tb.group("op").lower() in {"more", "greater", "higher"}
        vals = [v for it in items if (v := _parse_cell_decimal(it.quote)) is not None]
        if k1 >= 1 and k2 >= 1 and len(vals) >= max(k1, k2) and len({it.column for it in items}) == 1:
            asc = sorted(vals)
            desc = list(reversed(asc))
            lhs_vals = desc[:k1] if m_tb.group("dir1").lower() in {"largest", "highest", "biggest"} else asc[:k1]
            rhs_vals = desc[:k2] if m_tb.group("dir2").lower() in {"largest", "highest", "biggest"} else asc[:k2]
            lhs_sum = sum(lhs_vals, Decimal(0))
            rhs_sum = sum(rhs_vals, Decimal(0))
            verdict = "Yes" if ((lhs_sum > rhs_sum) if want_more else (lhs_sum < rhs_sum)) else "No"
            lhs_expr = " + ".join(_fmt_decimal(v) for v in lhs_vals)
            rhs_expr = " + ".join(_fmt_decimal(v) for v in rhs_vals)
            return f"**{verdict}**（{lhs_expr} = {_fmt_decimal(lhs_sum)} vs {rhs_expr} = {_fmt_decimal(rhs_sum)}）[{cit_idx}]。"

    # 3. Boolean largest segment vs sum of all other segments
    m_lvo = _LARGEST_VS_OTHERS_RE.search(question)
    if m_lvo:
        want_more = m_lvo.group("op").lower() in {"more", "greater", "higher"}
        vals = [v for it in items if (v := _parse_cell_decimal(it.quote)) is not None]
        if len(vals) >= 2 and len({it.column for it in items}) == 1:
            best = max(vals)
            others = list(vals)
            others.remove(best)
            others_sum = sum(others, Decimal(0))
            verdict = "Yes" if ((best > others_sum) if want_more else (best < others_sum)) else "No"
            rhs_expr = " + ".join(_fmt_decimal(v) for v in others)
            return f"**{verdict}**（{_fmt_decimal(best)} vs {rhs_expr} = {_fmt_decimal(others_sum)}）[{cit_idx}]。"

    # 4. Named sum comparison (e.g. 'Is the sum of Charismatic and Well-qualified more than A strong leader?')
    if _SUM_COMPARE_RE.search(question):
        m_cmp = re.search(r"(?:more|greater|higher|less|smaller|lower)\s+th[ae]n\s+(.+?)[?？]?$", question, re.I)
        want_more = bool(re.search(r"\b(?:more|greater|higher)\s+th[ae]n\b", question, re.I))
        if m_cmp and len(items) >= 2:
            rhs_text = m_cmp.group(1).casefold()
            lhs_items = [it for it in items if (it.row or "").casefold() not in rhs_text]
            rhs_items = [it for it in items if (it.row or "").casefold() in rhs_text]
            if lhs_items and rhs_items:
                lhs_vals = [v for it in lhs_items if (v := _parse_cell_decimal(it.quote)) is not None]
                rhs_vals = [v for it in rhs_items if (v := _parse_cell_decimal(it.quote)) is not None]
                if len(lhs_vals) == len(lhs_items) and len(rhs_vals) == len(rhs_items):
                    lhs_sum = sum(lhs_vals, Decimal(0))
                    rhs_sum = sum(rhs_vals, Decimal(0))
                    verdict = "Yes" if ((lhs_sum > rhs_sum) if want_more else (lhs_sum < rhs_sum)) else "No"
                    lhs_expr = " + ".join(_fmt_decimal(v) for v in lhs_vals)
                    return f"**{verdict}**（{lhs_expr} = {_fmt_decimal(lhs_sum)} vs {_fmt_decimal(rhs_sum)}）[{cit_idx}]。"

    # 5. Simple boolean exact-value verification (e.g. 'Is the percentage value of "STEM" segment 52?')
    if re.match(r"^\s*(?:is|was)\b", q_low) and len(items) == 1:
        cell_val = _parse_cell_decimal(items[0].quote)
        m_tail_num = re.search(r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*%?\s*[?？]?\s*$", question)
        if cell_val is not None and m_tail_num:
            claimed_val = _parse_cell_decimal(m_tail_num.group(1))
            if claimed_val is not None:
                verdict = "Yes" if abs(cell_val - claimed_val) <= Decimal("0.0001") else "No"
                return f"**{verdict}**（{items[0].row}：{items[0].quote}）[{cit_idx}]。"

    # 6. Percentage change / growth rate (runs strictly BEFORE raw difference so 'percent change' / 'growth rate' never returns raw subtraction!)
    if _PCT_CHANGE_RE.search(question):
        # Defer complex comparative percent-higher/lower queries unless strictly 2 single-metric items
        if re.search(r"\bpercent(?:age)?\s+(?:higher|lower|more|less)\b", q_low):
            return None
        # If the table already provides a dedicated Change (%) cell for the single target row, surface it directly
        change_cells = [
            it for it in items
            if "change" in (it.column or "").casefold() and "%" in f"{it.column or ''} {it.quote or ''}"
        ]
        if len(change_cells) == 1 and len({it.row for it in items}) == 1:
            cc = change_cells[0]
            return f"**{cc.quote}**（{cc.row} | {cc.column}）[{cit_idx}]。"
        if len(items) == 1 and ("change" in (items[0].column or "").casefold() or "%" in (items[0].quote or "")):
            return f"**{items[0].quote}**（{items[0].row} | {items[0].column}）[{cit_idx}]。"
        if len(items) == 2:
            v0 = _parse_cell_decimal(items[0].quote)
            v1 = _parse_cell_decimal(items[1].quote)
            if v0 is not None and v1 is not None:
                y0 = re.search(r"(?:19|20)\d{2}", f"{items[0].row} {items[0].column}")
                y1 = re.search(r"(?:19|20)\d{2}", f"{items[1].row} {items[1].column}")
                if y0 and y1 and int(y0.group(0)) > int(y1.group(0)):
                    newer, older = v0, v1
                else:
                    older, newer = v0, v1
                if older != 0:
                    pct = ((newer - older) / abs(older) * Decimal(100)).quantize(Decimal("0.1"))
                    return (
                        f"**{_fmt_decimal(pct)}%**（({_fmt_decimal(newer)} - {_fmt_decimal(older)}) "
                        f"/ {_fmt_decimal(abs(older))} × 100%）[{cit_idx}]。"
                    )
        return None

    # 7. Percentage of total (supports both vertical total row AND horizontal total column;
    #    guards conditional temporal filters like 'due after 2014' against matching row '2014'!)
    if _PCT_OF_TOTAL_RE.search(question) and len(items) == 2:
        after_m = re.search(r"\b(?:after|before|beyond)\s+((?:19|20)\d{2})\b", q_low)
        tot_item = next(
            (it for it in items if _TOTAL_AXIS_RE.search(it.row or "") or _TOTAL_AXIS_RE.search(it.column or "")),
            None,
        )
        part_item = next((it for it in items if it is not tot_item), None)
        if tot_item and part_item:
            if after_m:
                bound_y = after_m.group(1)
                part_axis = f"{part_item.row or ''} {part_item.column or ''}"
                if bound_y in part_axis and "thereafter" not in part_axis.casefold():
                    return None
            p_val = _parse_cell_decimal(part_item.quote)
            t_val = _parse_cell_decimal(tot_item.quote)
            if p_val is not None and t_val:
                pct = (p_val / t_val * Decimal(100)).quantize(Decimal("0.01"))
                return f"**{_fmt_decimal(pct)}%**（{_fmt_decimal(p_val)} / {_fmt_decimal(t_val)} × 100%）[{cit_idx}]。"
        return None

    # 8. Cumulative total return percentage (base 100 -> end value)
    if _CUM_RETURN_RE.search(question) and len(items) == 2:
        v0 = _parse_cell_decimal(items[0].quote)
        v1 = _parse_cell_decimal(items[1].quote)
        if v0 and v1 is not None:
            ret = ((v1 - v0) / v0 * Decimal(100)).quantize(Decimal("0.1"))
            return f"**{_fmt_decimal(ret)}%**（({_fmt_decimal(v1)} - {_fmt_decimal(v0)}) / {_fmt_decimal(v0)} × 100%）[{cit_idx}]。"

    # 9. Average X per Y (two columns of the same row) OR simple mean across periods/rows
    if _AVG_PER_RE.search(question) and len(items) == 2 and items[0].row == items[1].row:
        v0 = _parse_cell_decimal(items[0].quote)
        v1 = _parse_cell_decimal(items[1].quote)
        if v0 is not None and v1 and v1 != 0:
            ratio = (v0 / v1).quantize(Decimal("0.01"))
            return f"**{ratio}**（{_fmt_decimal(v0)} / {_fmt_decimal(v1)}）[{cit_idx}]。"
    if (
        _SIMPLE_AVG_RE.search(question)
        and not _AVG_PER_RE.search(question)
        and not _DIFF_RE.search(question)
        and not _PCT_CHANGE_RE.search(question)
        and not re.search(r"\b(?:than|compared\s+to|which|higher|lower|larger|smaller)\b", q_low)
        and len(items) >= 2
    ):
        same_col = len({it.column for it in items}) == 1
        same_row = len({it.row for it in items}) == 1
        # Guard against averaging heterogeneous stat columns (e.g. `annual average | maximum | minimum`)
        if same_row and not same_col:
            cols_low = [(it.column or "").casefold() for it in items]
            if any(w in c for c in cols_low for w in ("maximum", "minimum", "max", "min", "median")):
                same_row = False
        if same_col or same_row:
            vals = [v for it in items if (v := _parse_cell_decimal(it.quote)) is not None]
            if len(vals) == len(items):
                mean_val = (sum(vals, Decimal(0)) / Decimal(len(vals))).quantize(Decimal("0.01"))
                expr = " + ".join(_fmt_decimal(v) for v in vals)
                return f"**{_fmt_decimal(mean_val)}**（({expr}) / {len(vals)}）[{cit_idx}]。"

    # 10. K-th rank query (e.g. 'What was the 4th most popular emotion?')
    m_ord = _ORDINAL_RANK_RE.search(question)
    if m_ord:
        k = _ORD_MAP.get(m_ord.group("ord").lower(), 0)
        desc = m_ord.group("dir").lower() in {"most", "highest", "largest"}
        cols = list(dict.fromkeys(it.column for it in items if it.column))
        chosen_col = next((c for c in cols if c.strip().upper() == "NET"), cols[0] if len(cols) == 1 else None)
        if chosen_col and k >= 1:
            ranked: list[tuple[Decimal, EvidenceItem]] = []
            for it in items:
                if it.column == chosen_col:
                    val = _parse_cell_decimal(it.quote)
                    if val is not None:
                        ranked.append((val, it))
            ranked.sort(key=lambda pair: pair[0], reverse=desc)
            if len(ranked) >= k:
                target_val, target_item = ranked[k - 1]
                return f"第 {k} 位为 **{target_item.row}**（{target_item.column} = {target_item.quote}）[{target_item.citation_index}]。"

    # 11. Simple 2-cell difference (strictly excludes percent-change/ratio/non-weighted average/mean,
    #     while allowing 'percentage points' absolute difference!)
    if (
        _DIFF_RE.search(question)
        and not re.search(r"\b(?:percent(?!age\s+points?)|percentage(?!\s+points?)|ratio)\b|(?<!weighted\s)\b(?:average|mean)\b", q_low)
        and len(items) == 2
    ):
        v0 = _parse_cell_decimal(items[0].quote)
        v1 = _parse_cell_decimal(items[1].quote)
        if v0 is not None and v1 is not None:
            # Chronological newer - older when years differ and query asks change/increase/decrease/from X to Y
            y0 = re.search(r"(?:19|20)\d{2}", f"{items[0].row} {items[0].column}")
            y1 = re.search(r"(?:19|20)\d{2}", f"{items[1].row} {items[1].column}")
            is_directional = bool(
                re.search(r"\b(?:increase|decrease|change|changed|from\s+(?:19|20)\d{2}\s+to\s+(?:19|20)\d{2})\b", q_low)
            )
            if y0 and y1 and int(y0.group(0)) != int(y1.group(0)) and (is_directional or not re.search(r"\b(?:between|more\s+.*than)\b", q_low)):
                diff = (v0 - v1) if int(y0.group(0)) > int(y1.group(0)) else (v1 - v0)
            elif re.search(r"\b(?:between|more\s+.*than)\b", q_low):
                diff = abs(v0 - v1)
            else:
                diff = v1 - v0
            return f"**{_fmt_decimal(diff)}**（由 {_fmt_decimal(v0)} 与 {_fmt_decimal(v1)} 相减所得）[{cit_idx}]。"

    # 12. Single-extremum lookup (min / max / peak / biggest / larger / smaller).
    #     Strictly blocked for compound arithmetic/ratio/boolean/change queries AND domain noun-phrases
    #     like 'future minimum lease payments'! Supports both multi-row AND single-row multi-column series!
    uniq_rows_all = {it.row for it in items if it.row}
    uniq_cols_all = {it.column for it in items if it.column}
    has_compound_op = bool(
        re.search(
            r"\b(?:ratio|sum|average|mean|percent(?:age)?\s+(?:change|of\s+(?:the\s+)?total)|decline|reduction|sharpest|difference|net\s+change)\b|"
            r"^\s*(?:is|are|was|were|does|do|did)\b",
            q_low,
        )
    )
    cleaned_for_minmax = _NOUN_MOD_MINMAX_RE.sub("", question)
    want_min = bool(_SUPERLATIVE_MIN_RE.search(cleaned_for_minmax))
    want_max = bool(_SUPERLATIVE_MAX_RE.search(cleaned_for_minmax))
    if (
        not has_compound_op
        and (want_min or want_max)
        and not (want_min and want_max)
        and (len(uniq_rows_all) >= 2 or (len(uniq_rows_all) == 1 and len(uniq_cols_all) >= 2))
    ):
        scored_cells: list[tuple[Decimal, EvidenceItem]] = []
        for it in items:
            # Never include total/summary rows when finding the extremum among individual items
            if len(uniq_rows_all) >= 3 and _TOTAL_AXIS_RE.search(it.row or ""):
                continue
            val = _parse_cell_decimal(it.quote)
            if val is not None:
                scored_cells.append((val, it))
        if len(scored_cells) >= 2:
            best_val, best_item = (min if want_min else max)(scored_cells, key=lambda pair: pair[0])
            label_cn = "最低（最严格）" if want_min else "最高"
            if len(uniq_rows_all) == 1 and len(uniq_cols_all) >= 2:
                # Single-row horizontal time-series (e.g. 'In which year was Sensors the largest?' / 'When does the line reach peak?')
                return f"原表中{label_cn}为 **{best_item.column}**（{best_item.row}：**{best_item.quote}**）[{best_item.citation_index}]。"
            unit_m = re.search(r"[（(]([^（）()]{1,12})[）)]\s*$", best_item.column or "")
            unit_suffix = f" {unit_m.group(1)}" if unit_m and unit_m.group(1) not in best_item.quote else ""
            return f"原表中{label_cn}为 **{best_item.row}**（{best_item.column}：**{best_item.quote}{unit_suffix}**）[{best_item.citation_index}]。"

    return None


def _literal(value: str) -> str:
    # Source text must not generate spurious citation links or extra Markdown cells.
    return value.replace("\n", " ").replace("|", r"\|").replace("[", "［").replace("]", "］")


def render_cell_row(item: EvidenceItem) -> str:
    page_label = f"第 {item.page} 页" if item.page is not None else "页码未标"
    fields = [
        f"《{item.document_title}》",
        page_label,
        item.table or "",
        item.row or "",
        item.column or "",
        item.quote,
    ]
    return "| " + " | ".join(map(_literal, fields)) + f" | [{item.citation_index}] |"


def source_rows(bundle: EvidenceBundle, citations: Sequence[LiteratureCitation]) -> dict[str, EvidenceItem]:
    """Independently check the complete displayed tuple, including the citation and page."""
    result: dict[str, EvidenceItem] = {}
    for item in bundle.evidence:
        if not (item.row and item.column and item.quote):
            continue
        if not (1 <= item.citation_index <= len(citations)):
            continue
        citation = citations[item.citation_index - 1]
        if has_uncertain_table_marker(citation.snippet) or "待核" in item.quote:
            continue
        if (item.document_id, item.chunk_id, item.document_title, item.page) != (
            str(citation.document_id),
            str(citation.chunk_id),
            citation.document_title,
            citation.page_number,
        ):
            continue
        cell = TableCell(item.table, item.row, item.column, item.quote)
        if cell in markdown_table_cells(citation):
            result[render_cell_row(item)] = item
    return result


def table_lookup_answer(question: str, bundle: EvidenceBundle) -> str | None:
    """Bypass free-form generation for unambiguous direct table lookups (single/multi-row, column, or doc).

    Defers to the LLM whenever reasoning/interpretation is requested, coverage is not sufficient,
    or any matched cell/table has uncertain/待核 markers.
    """
    if bundle.coverage_status != "sufficient":
        return None
    subject = re.sub(r"《[^》]+》", "", question)
    if _REASONING_RE.search(subject):
        return None

    rows = source_rows(bundle, bundle.citations)
    if not rows:
        return None

    # Reject visual-only chart questions (e.g. 'How many colors are used?', 'green bars', 'leftmost bar')
    # that cannot be answered reliably from tabular data alone.
    if _VISUAL_ONLY_Q_RE.search(subject):
        return None
    if _VISUAL_COLOR_RE.search(subject):
        all_labels = " ".join(f"{it.row or ''} {it.column or ''}" for it in rows.values()).casefold()
        color_word = _VISUAL_COLOR_RE.search(subject).group(0).split()[0].casefold()
        if color_word not in all_labels:
            return None

    plan = build_query_plan(question)
    has_table_ref = any(kind in {"表", "图"} for kind, _ in plan.exact_refs)
    is_verbatim_req = "表号" in question and "原文" in question
    single_table_source = (
        len(bundle.citations) == 1
        and bool(markdown_table_cells(bundle.citations[0]))
    )
    is_direct_table_lookup = is_verbatim_req or (
        (
            has_table_ref
            or wants_tables(question)
            or single_table_source
            or (bool(plan.target_docs) and wants_measurement(question))
        )
        and bool(_DIRECT_LOOKUP_RE.search(subject))
    )
    if not is_direct_table_lookup:
        return None

    targets = plan.target_docs
    ordered: list[tuple[str, EvidenceItem]] = []
    if targets:
        if is_verbatim_req and not all(doc.startswith("《") for doc in targets):
            return None
        for doc in targets:
            found = [(row, item) for row, item in rows.items() if _doc_ref_matches(doc, item.document_title)]
            if not found:
                return None
            # For strict verbatim single-slot requests keep clean deterministic ordering;
            # allow multi-row / multi-column results per document up to a reasonable display bound.
            ordered.extend(found)
    else:
        if not (has_table_ref or wants_tables(question) or single_table_source):
            return None
        ordered = list(rows.items())

    max_rows = 48 if (_ROW_COUNT_RE.search(subject) or _ORDINAL_RANK_RE.search(subject)) else 16
    if not ordered or len(ordered) > max_rows:
        return None

    # Deduplicate rows while preserving order
    deduped: list[tuple[str, EvidenceItem]] = []
    seen_rows: set[str] = set()
    for row_text, item in ordered:
        if "待核" in item.quote or "待核" in (item.row or "") or "待核" in (item.column or ""):
            return None
        if row_text not in seen_rows:
            seen_rows.add(row_text)
            deduped.append((row_text, item))

    summary_line = None if is_verbatim_req else _deterministic_table_summary(question, deduped)
    # Fail-safe bypass invariant: when the question requires computation, aggregation, ranking,
    # or boolean judgment (and is NOT a raw verbatim lookup), NEVER hijack the pipeline with a
    # raw cell table dump when `_deterministic_table_summary` could not compute the answer —
    # return None so the LLM can reason over the table + full context!
    if not is_verbatim_req and summary_line is None:
        needs_summary = bool(
            _REQUIRES_COMPUTATION_RE.search(subject)
            or _ROW_COUNT_RE.search(subject)
            or _ORDINAL_RANK_RE.search(subject)
            or (
                (_SUPERLATIVE_MIN_RE.search(_NOUN_MOD_MINMAX_RE.sub("", subject))
                 or _SUPERLATIVE_MAX_RE.search(_NOUN_MOD_MINMAX_RE.sub("", subject)))
                and (len({it.row for _, it in deduped}) >= 2 or len({it.column for _, it in deduped}) >= 2)
            )
        )
        if needs_summary:
            return None
        # Percentage-of-currency / uncomputed share guard: if the question asks 'what percentage of ...'
        # and no deterministic percentage was computed, never return a raw currency cell (`$ 2455`) or a
        # share question containing `among`/`represented by`/`due to` — defer to LLM!
        if re.search(r"\bwhat\s+(?:is\s+the\s+)?percent(?:age)?\s+of\b", subject, re.I):
            has_currency_cell = any(re.search(r"[$€£¥￥]", it.quote or "") for _, it in deduped)
            asks_ratio_relation = bool(re.search(r"\b(?:among|represented\s+by|due\s+to|total|generated\s+from)\b", subject, re.I))
            if has_currency_cell or asks_ratio_relation:
                return None
        # Incomplete multi-year lookup guard: when a non-range question explicitly enumerates K >= 2
        # distinct 4-digit years (e.g. 'in fiscal 2029, 2018 and 2017 respectively') but fewer than K
        # years were matched in the cells, defer to LLM rather than outputting a partial raw table!
        if not re.search(r"(?:19|20)\d{2}\s*[-–—~]\s*(?:19|20)\d{2}|\b(?:after|before|beyond)\s+(?:19|20)\d{2}\b", subject, re.I):
            asked_years = list(dict.fromkeys(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", subject)))
            if len(asked_years) >= 2:
                matched_axis_text = " ".join(f"{it.row or ''} {it.column or ''}" for _, it in deduped)
                matched_years = {y for y in asked_years if y in matched_axis_text}
                if len(matched_years) < len(asked_years):
                    return None
    # For ordinal ranking queries on multi-column tables (e.g. ChartQA '4th most popular emotion'),
    # keep the ranked metric column so every ranked row fits cleanly inside the display table.
    display_rows = deduped
    if _ORDINAL_RANK_RE.search(subject):
        cols_present = list(dict.fromkeys(it.column for _, it in deduped if it.column))
        net_col = next((c for c in cols_present if c.strip().upper() == "NET"), None)
        if net_col:
            display_rows = [(rt, it) for rt, it in deduped if it.column == net_col]
    display_rows = display_rows[:16]
    lines: list[str] = []
    if summary_line:
        lines.append(summary_line)
        lines.append("")
    lines.extend([_HEADER, *(row_text for row_text, _ in display_rows)])
    has_approx = any(item.match_mode == "approximate" for _, item in display_rows)
    if has_approx and not is_verbatim_req:
        lines.append("")
        lines.append(TABLE_LOOKUP_NOTE)
    return "\n".join(lines)
