"""Pydantic data models shared across operator lab, catalog, and model inspector."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


TensorRole = Literal["input", "weight", "bias", "intermediate", "output"]
SupportStatus = Literal["demo", "doc_only", "custom"]
ShapeSource = Literal["file_declared", "static_inferred", "user_override", "runtime_measured", "unknown"]


class TensorSpec(BaseModel):
    name: str
    shape: list[int | str]
    dtype: str = "FLOAT"
    role: TensorRole = "input"
    optional: bool = False
    description_zh: str = ""


class TensorData(BaseModel):
    name: str
    shape: list[int]
    dtype: str = "FLOAT"
    role: TensorRole = "input"
    data: Any = None  # Nested list matching shape
    flat: list[float | int | bool] = Field(default_factory=list)
    size: int = 0
    description_zh: str = ""


class AttrSchema(BaseModel):
    name: str
    type: str  # "int", "float", "string", "ints", "floats", "bool"
    default: Any = None
    required: bool = False
    options: list[Any] | None = None
    min_value: float | None = None
    max_value: float | None = None
    description_zh: str = ""


class PresetInfo(BaseModel):
    id: str
    name_zh: str
    description_zh: str = ""


class FieldError(BaseModel):
    field: str  # e.g., "inputs.X.shape", "attrs.blocksize", "inputs.X"
    message_zh: str
    suggestion_zh: str = ""


class ValidationResult(BaseModel):
    valid: bool
    errors: list[FieldError] = Field(default_factory=list)


class StepHighlight(BaseModel):
    tensor_id: str  # e.g., "X", "W", "B", "Y", "linear", "reshape_cmp"
    coords: list[int]
    linear_index: int | None = None
    role: TensorRole = "input"
    group_id: str = "g0"  # Links matching source-target colors & badges
    label: str = ""       # Badge text e.g. "#1", "#2", "in", "w"
    value: float | int | bool | str | None = None


class StepWrite(BaseModel):
    tensor_id: str = "Y"
    coords: list[int]
    linear_index: int | None = None
    value: float | int | bool
    mode: Literal["set", "accumulate"] = "set"
    group_id: str = "g0"
    label: str = ""
    delta: float | int | None = None


class StepTransfer(BaseModel):
    from_tensor: str
    from_coords: list[int]
    to_tensor: str
    to_coords: list[int]
    group_id: str = "g0"
    label: str = ""
    value: float | int | bool | str | None = None


class PartialCalcItem(BaseModel):
    label: str
    input_coords: list[int] | None = None
    input_val: float | int | None = None
    weight_coords: list[int] | None = None
    weight_val: float | int | None = None
    product: float | int | None = None
    running_sum: float | int | None = None
    is_padding: bool = False
    note_zh: str = ""


class AnimationStep(BaseModel):
    index: int
    title_zh: str
    description_zh: str
    formula_latex: str = ""
    highlights: list[StepHighlight] = Field(default_factory=list)
    writes: list[StepWrite] = Field(default_factory=list)
    transfers: list[StepTransfer] = Field(default_factory=list)
    partial_calcs: list[PartialCalcItem] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class TraceRef(BaseModel):
    tensor_id: str
    coords: list[int]
    linear_index: int | None = None
    value: float | int | bool | str | None = None
    role: TensorRole = "input"
    note_zh: str = ""


class TraceEntry(BaseModel):
    key: str  # e.g., "Y:0,0,2,1"
    tensor_id: str
    coords: list[int]
    linear_index: int | None = None
    value: float | int | bool | str | None = None
    sources: list[TraceRef] = Field(default_factory=list)
    targets: list[TraceRef] = Field(default_factory=list)
    formula_zh: str = ""


class TraceMap(BaseModel):
    entries: dict[str, TraceEntry] = Field(default_factory=dict)


class ParamStats(BaseModel):
    input_elements: int = 0
    weight_elements: int = 0
    bias_elements: int = 0
    output_elements: int = 0
    trainable_params: int = 0
    estimated_macs: int | None = None
    notes_zh: str = ""


class ExplainPayload(BaseModel):
    principle_zh: str
    formulas_latex: list[str] = Field(default_factory=list)
    shape_derivation_zh: str = ""
    dtype_rules_zh: str = ""
    param_stats: ParamStats = Field(default_factory=ParamStats)
    code_numpy: str = ""
    code_pytorch: str = ""
    code_cpp: str = ""
    onnx_doc_url: str = ""
    deployment_notes_zh: str = ""


class OperatorMetadata(BaseModel):
    op_type: str
    domain: str = ""
    zh_name: str
    aliases: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    summary_zh: str
    support_status: SupportStatus = "demo"
    default_opset: int = 18
    min_opset: int = 1
    max_opset: int | None = None
    attr_schemas: list[AttrSchema] = Field(default_factory=list)
    presets: list[PresetInfo] = Field(default_factory=list)
    supports_bias: bool = False
    view_hints: dict[str, Any] = Field(default_factory=dict)


class SimulationResult(BaseModel):
    op_type: str
    metadata: OperatorMetadata
    valid: bool
    errors: list[FieldError] = Field(default_factory=list)
    opset: int = 18
    preset_id: str | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)
    inputs: list[TensorData] = Field(default_factory=list)
    outputs: list[TensorData] = Field(default_factory=list)
    shape_info: dict[str, Any] = Field(default_factory=dict)
    steps: list[AnimationStep] = Field(default_factory=list)
    total_steps_estimated: int = 0
    truncated: bool = False
    truncation_note_zh: str = ""
    trace_map: TraceMap = Field(default_factory=TraceMap)
    explain: ExplainPayload | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class CatalogSchemaIO(BaseModel):
    name: str
    description: str = ""
    types: list[str] = Field(default_factory=list)
    optional: bool = False
    variadic: bool = False


class CatalogSchemaAttr(BaseModel):
    name: str
    type: str = ""
    required: bool = False
    default_value: str = ""
    description: str = ""


class CatalogOperator(BaseModel):
    op_type: str
    domain: str = ""
    zh_name: str
    aliases: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    summary_zh: str = ""
    support_status: SupportStatus = "doc_only"
    since_version: int = 1
    available_opsets: list[int] = Field(default_factory=list)
    doc_summary: str = ""
    inputs: list[CatalogSchemaIO] = Field(default_factory=list)
    outputs: list[CatalogSchemaIO] = Field(default_factory=list)
    attributes: list[CatalogSchemaAttr] = Field(default_factory=list)
    onnx_doc_url: str = ""


class MatchSpan(BaseModel):
    field: str
    text: str
    start: int
    end: int


class CatalogSearchHit(BaseModel):
    operator: CatalogOperator
    score: float
    match_spans: list[MatchSpan] = Field(default_factory=list)


# --- Model Inspector Schemas ---

class TensorValueInfo(BaseModel):
    name: str
    shape: list[int | str] = Field(default_factory=list)
    dtype: str = "UNKNOWN"
    shape_source: ShapeSource = "unknown"
    is_initializer: bool = False
    is_optional_missing: bool = False
    preview_values: list[float | int | bool | str] | None = None


class ModelAttrInfo(BaseModel):
    name: str
    type: str
    value: Any = None
    default_value: Any = None
    is_default: bool = False


class ModelSummary(BaseModel):
    model_id: str
    filename: str
    ir_version: int
    producer_name: str = ""
    producer_version: str = ""
    opset_imports: dict[str, int] = Field(default_factory=dict)
    node_count: int = 0
    initializer_count: int = 0
    initializer_total_bytes: int = 0
    inputs: list[TensorValueInfo] = Field(default_factory=list)
    outputs: list[TensorValueInfo] = Field(default_factory=list)
    op_counts: dict[str, int] = Field(default_factory=dict)
    missing_external_files: list[str] = Field(default_factory=list)
    external_files_loaded: list[str] = Field(default_factory=list)
    warnings_zh: list[str] = Field(default_factory=list)
    has_dynamic_shapes: bool = False


class GraphNodeDTO(BaseModel):
    node_id: str
    index: int
    name: str
    display_name: str
    op_type: str
    domain: str = ""
    zh_name: str = ""
    support_status: SupportStatus = "doc_only"
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    is_io: bool = False
    io_kind: Literal["input", "output", ""] = ""
    shape_label: str = ""


class GraphEdgeDTO(BaseModel):
    id: str
    source: str
    target: str
    tensor_name: str
    shape_label: str = ""
    dtype: str = ""


class GraphPayload(BaseModel):
    model_id: str
    view_mode: Literal["full", "neighborhood"] = "full"
    total_nodes: int
    displayed_op_nodes: int = 0
    constant_nodes: int = 0
    rendered_nodes: int
    windowed: bool = False
    center_node_id: str | None = None
    hops: int = 3
    hide_constants: bool = True
    window_note_zh: str = ""
    output_to_node_id: dict[str, str] = Field(default_factory=dict)
    nodes: list[GraphNodeDTO] = Field(default_factory=list)
    edges: list[GraphEdgeDTO] = Field(default_factory=list)


class NodeSearchHit(BaseModel):
    node_id: str
    index: int
    name: str
    display_name: str
    op_type: str
    matched_in: str
    matched_text: str


class NodeDetailDTO(BaseModel):
    model_id: str
    node_id: str
    index: int
    name: str
    display_name: str
    op_type: str
    domain: str = ""
    opset: int = 18
    zh_name: str = ""
    support_status: SupportStatus = "doc_only"
    inputs: list[TensorValueInfo] = Field(default_factory=list)
    outputs: list[TensorValueInfo] = Field(default_factory=list)
    attributes: list[ModelAttrInfo] = Field(default_factory=list)
    upstream_node_ids: list[str] = Field(default_factory=list)
    downstream_node_ids: list[str] = Field(default_factory=list)
    param_count: int = 0
    weight_memory_bytes: int = 0
    activation_memory_bytes: int | None = None
    estimated_macs: int | None = None
    estimated_flops: int | None = None
    warnings_zh: list[str] = Field(default_factory=list)


class TensorDetailDTO(BaseModel):
    model_id: str
    name: str
    shape: list[int | str] = Field(default_factory=list)
    dtype: str = "UNKNOWN"
    shape_source: ShapeSource = "unknown"
    is_initializer: bool = False
    element_count: int | None = None
    memory_bytes: int | None = None
    producer_node_id: str | None = None
    producer_display: str = ""
    consumer_node_ids: list[str] = Field(default_factory=list)
    consumer_displays: list[str] = Field(default_factory=list)
    preview_values: list[float | int | bool | str] | None = None


class TeachingSubstitution(BaseModel):
    item: str
    original: str
    adapted: str
    reason_zh: str


class TeachingAdaptationDTO(BaseModel):
    can_teach: bool
    can_preserve_semantics: bool
    reason_zh: str = ""
    downscaled: bool = False
    substitutions: list[TeachingSubstitution] = Field(default_factory=list)
    simulation: SimulationResult | None = None
