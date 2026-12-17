"""Catalog & bilingual alias search tests."""

from __future__ import annotations

from backend.app import operators  # noqa: F401
from backend.app.core.schema_loader import search_catalog


def test_chinese_and_alias_search():
    for q in ("转置卷积", "反卷积"):
        hits = search_catalog(q)
        assert hits, f"Expected hits for {q}"
        assert hits[0].operator.op_type == "ConvTranspose"

    for q in ("PixelShuffle", "pixelshuffle", "像素重排"):
        hits = search_catalog(q)
        assert hits, f"Expected hits for {q}"
        assert hits[0].operator.op_type == "DepthToSpace"

    up_ops = {h.operator.op_type for h in search_catalog("上采样")}
    assert {"Resize", "ConvTranspose", "DepthToSpace"}.issubset(up_ops)

    conv_ops = {h.operator.op_type for h in search_catalog("conv")}
    assert "Conv" in conv_ops and "ConvTranspose" in conv_ops and len(conv_ops) >= 3


def test_exact_match_priority_and_filters():
    hits = search_catalog("Conv")
    assert hits[0].operator.op_type == "Conv"

    hits_cat = search_catalog("", category="形状与重排", support_status="demo")
    op_types = {h.operator.op_type for h in hits_cat}
    assert {"DepthToSpace", "SpaceToDepth", "Reshape", "Transpose"}.issubset(op_types)

    hits_opset1 = search_catalog("Conv", opset=1)
    assert any(h.operator.op_type == "Conv" for h in hits_opset1)
