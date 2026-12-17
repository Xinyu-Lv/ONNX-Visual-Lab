"""Operator Lab simulation, validation, and tensor generation API endpoints."""

from __future__ import annotations

from typing import Any
from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel, Field

from ..core.i18n import localize_simulation, normalize_lang, translate_error_message
from ..core.registry import get_operator
from ..core.tensor_utils import generate_tensor_values, ndarray_to_tensor_data
from ..core.types import TensorData, TensorRole

router = APIRouter(prefix="/api/lab", tags=["lab"])


class SimulateRequest(BaseModel):
    op_type: str
    preset_id: str | None = None
    opset: int | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)
    inputs: list[TensorData] | None = None


class GenerateTensorRequest(BaseModel):
    name: str = "X"
    shape: list[int]
    dtype: str = "FLOAT"
    role: TensorRole = "input"
    mode: str = "sequential"  # sequential | random_int | random_float | zeros | ones
    seed: int = 42
    low: float = -5.0
    high: float = 5.0


@router.get("/default/{op_type}")
def get_default_simulation(
    op_type: str,
    preset_id: str | None = Query(default=None),
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    op = get_operator(op_type)
    if op is None:
        msg = f"Operator '{op_type}' does not have an interactive animation yet." if eff_lang == "en" else f"算子 '{op_type}' 暂未实现可交互动画演示。"
        raise HTTPException(status_code=404, detail=msg)
    sim = op.simulate(preset_id=preset_id)
    return localize_simulation(sim.model_dump(), eff_lang)


@router.post("/simulate")
def simulate_operator(
    req: SimulateRequest,
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    op = get_operator(req.op_type)
    if op is None:
        msg = f"Operator '{req.op_type}' does not have an interactive animation yet." if eff_lang == "en" else f"算子 '{req.op_type}' 暂未实现可交互动画演示。"
        raise HTTPException(status_code=404, detail=msg)
    sim = op.simulate(
        inputs=req.inputs,
        attrs=req.attrs,
        opset=req.opset,
        preset_id=req.preset_id,
    )
    return localize_simulation(sim.model_dump(), eff_lang)


@router.post("/validate")
def validate_operator(
    req: SimulateRequest,
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    op = get_operator(req.op_type)
    if op is None:
        msg = f"Operator '{req.op_type}' does not have an interactive animation yet." if eff_lang == "en" else f"算子 '{req.op_type}' 暂未实现可交互动画演示。"
        raise HTTPException(status_code=404, detail=msg)
    def_inputs, def_attrs, def_opset = op.default_inputs(req.preset_id)
    eff_inputs = req.inputs if req.inputs is not None else def_inputs
    eff_attrs = {**def_attrs, **req.attrs}
    eff_opset = req.opset if req.opset is not None else def_opset
    res = op.validate(eff_inputs, eff_attrs, eff_opset).model_dump()
    if eff_lang == "en" and res.get("errors"):
        res["errors"] = [
            {**e, "message_zh": translate_error_message(e.get("message_zh", ""), "en")}
            for e in res["errors"]
        ]
    return res


@router.post("/generate_tensor")
def generate_tensor(req: GenerateTensorRequest):
    if not req.shape or any(d <= 0 for d in req.shape):
        raise HTTPException(status_code=400, detail=f"张量形状各维必须为正整数，当前为 {req.shape}。")
    total = 1
    for d in req.shape:
        total *= d
    if total > 4096:
        raise HTTPException(status_code=400, detail=f"教学编辑张量元素数 ({total}) 超过上限 4096。")
    arr = generate_tensor_values(req.shape, req.dtype, req.mode, seed=req.seed, low=req.low, high=req.high)
    td = ndarray_to_tensor_data(req.name, arr, req.dtype, req.role)
    return td.model_dump()
