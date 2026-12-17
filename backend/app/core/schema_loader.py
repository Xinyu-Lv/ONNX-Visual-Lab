"""ONNX local schema catalog loader, Chinese metadata merger, and ranked search."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import onnx
from onnx import defs, helper

from .operator_catalog_zh import CATEGORIES, OPERATOR_ZH_METADATA
from .registry import get_all_operators, list_demo_op_types
from .types import (
    CatalogOperator,
    CatalogSchemaAttr,
    CatalogSchemaIO,
    CatalogSearchHit,
    MatchSpan,
)


def _extract_attr_default(attr_obj: Any) -> str:
    dv = getattr(attr_obj, "default_value", None)
    if dv is None or not getattr(dv, "name", ""):
        return ""
    try:
        val = helper.get_attribute_value(dv)
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="replace")
        return str(val)
    except Exception:
        return ""


def _parse_io_list(formal_params: Any) -> list[CatalogSchemaIO]:
    result: list[CatalogSchemaIO] = []
    for p in formal_params:
        opt_str = str(getattr(p, "option", ""))
        result.append(
            CatalogSchemaIO(
                name=p.name,
                description=(p.description or "").strip()[:300],
                types=list(getattr(p, "types", []) or []),
                optional=("Optional" in opt_str),
                variadic=("Variadic" in opt_str),
            )
        )
    return result


def _parse_attr_list(attributes: dict[str, Any]) -> list[CatalogSchemaAttr]:
    result: list[CatalogSchemaAttr] = []
    for name, attr in attributes.items():
        type_str = str(getattr(attr, "type", "")).replace("AttrType.", "")
        result.append(
            CatalogSchemaAttr(
                name=name,
                type=type_str,
                required=bool(getattr(attr, "required", False)),
                default_value=_extract_attr_default(attr),
                description=(getattr(attr, "description", "") or "").strip()[:300],
            )
        )
    return result


@lru_cache(maxsize=1)
def _load_all_schemas_indexed() -> dict[tuple[str, str], list[Any]]:
    indexed: dict[tuple[str, str], list[Any]] = {}
    for schema in defs.get_all_schemas_with_history():
        key = (schema.domain or "", schema.name)
        indexed.setdefault(key, []).append(schema)
    for key in indexed:
        indexed[key].sort(key=lambda s: int(s.since_version))
    return indexed


def get_schema_for_op(op_type: str, domain: str = "", opset: int | None = None) -> Any | None:
    indexed = _load_all_schemas_indexed()
    versions = indexed.get((domain or "", op_type))
    if not versions:
        return None
    if opset is None:
        return versions[-1]
    chosen = None
    for s in versions:
        if int(s.since_version) <= int(opset):
            chosen = s
    return chosen or versions[0]


def get_catalog(refresh_demo: bool = True) -> list[CatalogOperator]:
    indexed = _load_all_schemas_indexed()
    demo_ops = get_all_operators()
    demo_set = set(demo_ops.keys())
    operators: list[CatalogOperator] = []

    # Group by (domain, op_type)
    for (domain, op_type), versions in indexed.items():
        latest = versions[-1]
        available_opsets = sorted({int(s.since_version) for s in versions})
        zh_info = OPERATOR_ZH_METADATA.get(op_type, {})
        reg_meta = demo_ops[op_type].metadata() if (op_type in demo_ops and domain in ("", "ai.onnx")) else None

        zh_name = zh_info.get("zh_name") or (reg_meta.zh_name if reg_meta else op_type)
        categories = list(zh_info.get("categories") or (reg_meta.categories if reg_meta else []))
        if not categories:
            if domain == "ai.onnx.ml":
                categories = ["传统机器学习"]
            else:
                categories = ["其他 ONNX 算子"]
        aliases = list(dict.fromkeys(list(zh_info.get("aliases", [])) + (list(reg_meta.aliases) if reg_meta else [])))
        summary_zh = zh_info.get("summary_zh") or (reg_meta.summary_zh if reg_meta else "")
        if not summary_zh:
            doc = (latest.doc or "").strip().splitlines()
            summary_zh = doc[0][:160] if doc else f"ONNX 标准算子 {op_type}"

        status = "demo" if (op_type in demo_set and domain in ("", "ai.onnx")) else "doc_only"
        doc_url = f"https://onnx.ai/onnx/operators/onnx__{op_type}.html" if domain in ("", "ai.onnx") else ""

        operators.append(
            CatalogOperator(
                op_type=op_type,
                domain=domain,
                zh_name=zh_name,
                aliases=aliases,
                categories=categories,
                summary_zh=summary_zh,
                support_status=status,
                since_version=int(latest.since_version),
                available_opsets=available_opsets,
                doc_summary=(latest.doc or "").strip()[:600],
                inputs=_parse_io_list(latest.inputs),
                outputs=_parse_io_list(latest.outputs),
                attributes=_parse_attr_list(latest.attributes),
                onnx_doc_url=doc_url,
            )
        )

    # Sort: demo operators first, then standard domain "", then alphabetical
    operators.sort(key=lambda o: (0 if o.support_status == "demo" else 1, 0 if o.domain == "" else 1, o.op_type))
    return operators


def get_operator_catalog_detail(op_type: str, domain: str = "", opset: int | None = None) -> CatalogOperator | None:
    schema = get_schema_for_op(op_type, domain=domain, opset=opset)
    demo_ops = get_all_operators()
    demo_set = set(demo_ops.keys())
    if schema is None:
        return None
    indexed = _load_all_schemas_indexed()
    versions = indexed.get((domain or "", op_type), [schema])
    available_opsets = sorted({int(s.since_version) for s in versions})
    zh_info = OPERATOR_ZH_METADATA.get(op_type, {})
    reg_meta = demo_ops[op_type].metadata() if (op_type in demo_ops and domain in ("", "ai.onnx")) else None
    status = "demo" if (op_type in demo_set and (domain in ("", "ai.onnx"))) else "doc_only"
    return CatalogOperator(
        op_type=op_type,
        domain=domain,
        zh_name=zh_info.get("zh_name") or (reg_meta.zh_name if reg_meta else op_type),
        aliases=list(dict.fromkeys(list(zh_info.get("aliases", [])) + (list(reg_meta.aliases) if reg_meta else []))),
        categories=list(zh_info.get("categories") or (reg_meta.categories if reg_meta else ["其他 ONNX 算子"])),
        summary_zh=zh_info.get("summary_zh") or (reg_meta.summary_zh if reg_meta else ((schema.doc or "").strip().splitlines()[0][:160] if (schema.doc or "").strip() else op_type)),
        support_status=status,
        since_version=int(schema.since_version),
        available_opsets=available_opsets,
        doc_summary=(schema.doc or "").strip()[:1200],
        inputs=_parse_io_list(schema.inputs),
        outputs=_parse_io_list(schema.outputs),
        attributes=_parse_attr_list(schema.attributes),
        onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{op_type}.html" if domain in ("", "ai.onnx") else "",
    )


def search_catalog(
    query: str = "",
    category: str | None = None,
    opset: int | None = None,
    support_status: str | None = None,
    domain: str | None = None,
    limit: int = 100,
) -> list[CatalogSearchHit]:
    from .i18n import CATEGORY_EN, OP_EN_META
    en_to_zh_cat = {v.lower(): k for k, v in CATEGORY_EN.items()}
    norm_cat = en_to_zh_cat.get(category.strip().lower(), category) if category else None

    all_ops = get_catalog()
    q = (query or "").strip()
    q_low = q.lower()

    hits: list[CatalogSearchHit] = []
    for op in all_ops:
        if domain is not None and op.domain != domain:
            continue
        if norm_cat and norm_cat not in ("全部", "All") and norm_cat not in op.categories:
            continue
        if support_status and support_status != "all" and op.support_status != support_status:
            continue
        if opset is not None:
            if not any(v <= opset for v in op.available_opsets):
                continue

        if not q_low:
            base_score = 100.0 if op.support_status == "demo" else 10.0
            hits.append(CatalogSearchHit(operator=op, score=base_score, match_spans=[]))
            continue

        score = 0.0
        spans: list[MatchSpan] = []

        op_low = op.op_type.lower()
        zh_low = op.zh_name.lower()

        if op_low == q_low:
            score += 1000.0
            spans.append(MatchSpan(field="op_type", text=op.op_type, start=0, end=len(op.op_type)))
        elif op_low.startswith(q_low):
            score += 650.0
            spans.append(MatchSpan(field="op_type", text=op.op_type, start=0, end=len(q)))
        else:
            pos = op_low.find(q_low)
            if pos >= 0:
                score += 420.0 - pos * 2.0
                spans.append(MatchSpan(field="op_type", text=op.op_type, start=pos, end=pos + len(q)))

        if zh_low == q_low:
            score += 950.0
            spans.append(MatchSpan(field="zh_name", text=op.zh_name, start=0, end=len(op.zh_name)))
        else:
            pos = zh_low.find(q_low)
            if pos >= 0:
                score += 550.0 - pos * 2.0
                spans.append(MatchSpan(field="zh_name", text=op.zh_name, start=pos, end=pos + len(q)))

        for alias in op.aliases:
            al_low = alias.lower()
            if al_low == q_low:
                score += 900.0
                spans.append(MatchSpan(field="alias", text=alias, start=0, end=len(alias)))
            elif al_low.startswith(q_low):
                score += 520.0
                spans.append(MatchSpan(field="alias", text=alias, start=0, end=len(q)))
            else:
                pos = al_low.find(q_low)
                if pos >= 0:
                    score += 360.0 - pos
                    spans.append(MatchSpan(field="alias", text=alias, start=pos, end=pos + len(q)))

        sum_low = op.summary_zh.lower()
        pos = sum_low.find(q_low)
        if pos >= 0:
            score += 180.0
            spans.append(MatchSpan(field="summary_zh", text=op.summary_zh, start=pos, end=pos + len(q)))

        en_sum = OP_EN_META.get(op.op_type, {}).get("summary", "").lower()
        if en_sum and q_low in en_sum:
            score += 160.0
        elif op.doc_summary and q_low in op.doc_summary.lower():
            score += 110.0

        if score > 0:
            if op.support_status == "demo":
                score += 40.0
            if op.domain == "":
                score += 20.0
            hits.append(CatalogSearchHit(operator=op, score=score, match_spans=spans))

    hits.sort(key=lambda h: (-h.score, 0 if h.operator.domain == "" else 1, h.operator.op_type))
    return hits[:limit]


def get_categories_summary() -> list[dict[str, Any]]:
    all_ops = get_catalog()
    std_ops = [o for o in all_ops if o.domain in ("", "ai.onnx")]
    counts: dict[str, int] = {c: 0 for c in CATEGORIES}
    demo_counts: dict[str, int] = {c: 0 for c in CATEGORIES}
    for op in std_ops:
        for c in op.categories:
            counts[c] = counts.get(c, 0) + 1
            if op.support_status == "demo":
                demo_counts[c] = demo_counts.get(c, 0) + 1

    def _entry(name: str, total: int, demo: int) -> dict[str, Any]:
        pct = round((demo / total) * 100.0, 1) if total > 0 else 0.0
        return {"name": name, "count": total, "demo_count": demo, "coverage_pct": pct}

    total_std = len(std_ops)
    total_demo = sum(1 for o in std_ops if o.support_status == "demo")
    result = [_entry("全部", total_std, total_demo)]
    for c in CATEGORIES:
        result.append(_entry(c, counts.get(c, 0), demo_counts.get(c, 0)))
    extra_cats = [c for c in counts if c not in CATEGORIES]
    for c in extra_cats:
        result.append(_entry(c, counts[c], demo_counts.get(c, 0)))
    return result


def get_coverage_summary() -> dict[str, Any]:
    all_ops = get_catalog()
    std_ops = [o for o in all_ops if o.domain in ("", "ai.onnx")]
    demo_cnt = sum(1 for o in std_ops if o.support_status == "demo")
    doc_cnt = len(std_ops) - demo_cnt
    pct = round((demo_cnt / len(std_ops)) * 100.0, 1) if std_ops else 0.0
    return {
        "total_all": len(all_ops),
        "total_standard": len(std_ops),
        "demo_count": demo_cnt,
        "doc_only_count": doc_cnt,
        "coverage_pct": pct,
    }
