"""Catalog & search API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Header, HTTPException, Query

from ..core.i18n import (
    localize_catalog_operator,
    localize_catalog_response,
    normalize_lang,
)
from ..core.schema_loader import (
    get_categories_summary,
    get_coverage_summary,
    get_operator_catalog_detail,
    search_catalog,
)

router = APIRouter(prefix="/api/catalog", tags=["catalog"])


@router.get("")
def list_catalog(
    category: str | None = Query(default=None),
    opset: int | None = Query(default=None),
    support_status: str | None = Query(default=None),
    domain: str | None = Query(default=None),
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    hits = search_catalog(
        query="",
        category=category,
        opset=opset,
        support_status=support_status,
        domain=domain,
        limit=500,
    )
    payload = {
        "coverage_summary": get_coverage_summary(),
        "categories": get_categories_summary(),
        "total": len(hits),
        "operators": [h.operator.model_dump() for h in hits],
    }
    return localize_catalog_response(payload, eff_lang)


@router.get("/search")
def search_operators(
    q: str = Query(default=""),
    category: str | None = Query(default=None),
    opset: int | None = Query(default=None),
    support_status: str | None = Query(default=None),
    domain: str | None = Query(default=None),
    limit: int = Query(default=80, ge=1, le=300),
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    hits = search_catalog(
        query=q,
        category=category,
        opset=opset,
        support_status=support_status,
        domain=domain,
        limit=limit,
    )
    payload = {
        "query": q,
        "total": len(hits),
        "hits": [h.model_dump() for h in hits],
    }
    return localize_catalog_response(payload, eff_lang)


@router.get("/{op_type}")
def get_operator_detail(
    op_type: str,
    domain: str = Query(default=""),
    opset: int | None = Query(default=None),
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    detail = get_operator_catalog_detail(op_type=op_type, domain=domain, opset=opset)
    if detail is None:
        msg = f"Operator '{op_type}' not found in local ONNX schema." if eff_lang == "en" else f"未在本地 ONNX Schema 中找到算子 '{op_type}'（domain='{domain}'）。"
        raise HTTPException(status_code=404, detail=msg)
    return localize_catalog_operator(detail.model_dump(), eff_lang)
