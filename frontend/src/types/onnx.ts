export type TensorRole = "input" | "weight" | "bias" | "intermediate" | "output";
export type SupportStatus = "demo" | "doc_only" | "custom";
export type ShapeSource = "file_declared" | "static_inferred" | "user_override" | "runtime_measured" | "unknown";

export interface TensorData {
  name: string;
  shape: number[];
  dtype: string;
  role: TensorRole;
  data: unknown;
  flat: (number | boolean)[];
  size: number;
  description_zh?: string;
}

export interface AttrSchema {
  name: string;
  type: string;
  default: unknown;
  required: boolean;
  options?: unknown[] | null;
  min_value?: number | null;
  max_value?: number | null;
  description_zh: string;
}

export interface PresetInfo {
  id: string;
  name_zh: string;
  description_zh: string;
}

export interface FieldError {
  field: string;
  message_zh: string;
  suggestion_zh?: string;
}

export interface StepHighlight {
  tensor_id: string;
  coords: number[];
  linear_index?: number | null;
  role: TensorRole;
  group_id: string;
  label: string;
  value?: number | boolean | string | null;
}

export interface StepWrite {
  tensor_id: string;
  coords: number[];
  linear_index?: number | null;
  value: number | boolean;
  mode: "set" | "accumulate";
  group_id: string;
  label: string;
  delta?: number | null;
}

export interface StepTransfer {
  from_tensor: string;
  from_coords: number[];
  to_tensor: string;
  to_coords: number[];
  group_id: string;
  label: string;
  value?: number | boolean | string | null;
}

export interface PartialCalcItem {
  label: string;
  input_coords?: number[] | null;
  input_val?: number | null;
  weight_coords?: number[] | null;
  weight_val?: number | null;
  product?: number | null;
  running_sum?: number | null;
  is_padding?: boolean;
  note_zh?: string;
}

export interface AnimationStep {
  index: number;
  title_zh: string;
  description_zh: string;
  formula_latex: string;
  highlights: StepHighlight[];
  writes: StepWrite[];
  transfers: StepTransfer[];
  partial_calcs: PartialCalcItem[];
  extra?: Record<string, unknown>;
}

export interface TraceRef {
  tensor_id: string;
  coords: number[];
  linear_index?: number | null;
  value?: number | boolean | string | null;
  role: TensorRole;
  note_zh: string;
}

export interface TraceEntry {
  key: string;
  tensor_id: string;
  coords: number[];
  linear_index?: number | null;
  value?: number | boolean | string | null;
  sources: TraceRef[];
  targets: TraceRef[];
  formula_zh: string;
}

export interface TraceMap {
  entries: Record<string, TraceEntry>;
}

export interface ParamStats {
  input_elements: number;
  weight_elements: number;
  bias_elements: number;
  output_elements: number;
  trainable_params: number;
  estimated_macs?: number | null;
  notes_zh?: string;
}

export interface ExplainPayload {
  principle_zh: string;
  formulas_latex: string[];
  shape_derivation_zh: string;
  dtype_rules_zh: string;
  param_stats: ParamStats;
  code_numpy: string;
  code_pytorch: string;
  code_cpp: string;
  onnx_doc_url: string;
  deployment_notes_zh: string;
}

export interface OperatorMetadata {
  op_type: string;
  domain: string;
  zh_name: string;
  aliases: string[];
  categories: string[];
  summary_zh: string;
  support_status: SupportStatus;
  default_opset: number;
  min_opset: number;
  max_opset?: number | null;
  attr_schemas: AttrSchema[];
  presets: PresetInfo[];
  supports_bias: boolean;
  view_hints: Record<string, unknown>;
}

export interface SimulationResult {
  op_type: string;
  metadata: OperatorMetadata;
  valid: boolean;
  errors: FieldError[];
  opset: number;
  preset_id?: string | null;
  attrs: Record<string, unknown>;
  inputs: TensorData[];
  outputs: TensorData[];
  shape_info: Record<string, unknown>;
  steps: AnimationStep[];
  total_steps_estimated: number;
  truncated: boolean;
  truncation_note_zh: string;
  trace_map: TraceMap;
  explain?: ExplainPayload | null;
  extra: Record<string, unknown>;
}

export interface CatalogSchemaIO {
  name: string;
  description: string;
  types: string[];
  optional: boolean;
  variadic: boolean;
}

export interface CatalogSchemaAttr {
  name: string;
  type: string;
  required: boolean;
  default_value: string;
  description: string;
}

export interface CatalogOperator {
  op_type: string;
  domain: string;
  zh_name: string;
  aliases: string[];
  categories: string[];
  summary_zh: string;
  support_status: SupportStatus;
  since_version: number;
  available_opsets: number[];
  doc_summary: string;
  inputs: CatalogSchemaIO[];
  outputs: CatalogSchemaIO[];
  attributes: CatalogSchemaAttr[];
  onnx_doc_url: string;
}

export interface MatchSpan {
  field: string;
  text: string;
  start: number;
  end: number;
}

export interface CatalogSearchHit {
  operator: CatalogOperator;
  score: number;
  match_spans: MatchSpan[];
}

export interface CategorySummary {
  name: string;
  count: number;
  demo_count: number;
  coverage_pct?: number;
}

export interface CoverageSummary {
  total_all: number;
  total_standard: number;
  demo_count: number;
  doc_only_count: number;
  coverage_pct: number;
}

export interface TensorValueInfo {
  name: string;
  shape: (number | string)[];
  dtype: string;
  shape_source: ShapeSource;
  is_initializer: boolean;
  is_optional_missing: boolean;
  preview_values?: (number | boolean | string)[] | null;
}

export interface ModelAttrInfo {
  name: string;
  type: string;
  value: unknown;
  default_value: unknown;
  is_default: boolean;
}

export interface ModelSummary {
  model_id: string;
  filename: string;
  ir_version: number;
  producer_name: string;
  producer_version: string;
  opset_imports: Record<string, number>;
  node_count: number;
  initializer_count: number;
  initializer_total_bytes: number;
  inputs: TensorValueInfo[];
  outputs: TensorValueInfo[];
  op_counts: Record<string, number>;
  missing_external_files: string[];
  external_files_loaded: string[];
  warnings_zh: string[];
  has_dynamic_shapes: boolean;
}

export interface GraphNodeDTO {
  node_id: string;
  index: number;
  name: string;
  display_name: string;
  op_type: string;
  domain: string;
  zh_name: string;
  support_status: SupportStatus;
  inputs: string[];
  outputs: string[];
  is_io: boolean;
  io_kind: "input" | "output" | "";
  shape_label: string;
}

export interface GraphEdgeDTO {
  id: string;
  source: string;
  target: string;
  tensor_name: string;
  shape_label: string;
  dtype: string;
}

export type GraphViewMode = "full" | "neighborhood";

export interface GraphPayload {
  model_id: string;
  view_mode: GraphViewMode;
  total_nodes: number;
  displayed_op_nodes: number;
  constant_nodes: number;
  rendered_nodes: number;
  windowed: boolean;
  center_node_id?: string | null;
  hops: number;
  hide_constants: boolean;
  window_note_zh: string;
  output_to_node_id?: Record<string, string>;
  nodes: GraphNodeDTO[];
  edges: GraphEdgeDTO[];
}

export interface NodeSearchHit {
  node_id: string;
  index: number;
  name: string;
  display_name: string;
  op_type: string;
  matched_in: string;
  matched_text: string;
}

export interface NodeDetailDTO {
  model_id: string;
  node_id: string;
  index: number;
  name: string;
  display_name: string;
  op_type: string;
  domain: string;
  opset: number;
  zh_name: string;
  support_status: SupportStatus;
  inputs: TensorValueInfo[];
  outputs: TensorValueInfo[];
  attributes: ModelAttrInfo[];
  upstream_node_ids: string[];
  downstream_node_ids: string[];
  param_count: number;
  weight_memory_bytes: number;
  activation_memory_bytes: number | null;
  estimated_macs: number | null;
  estimated_flops: number | null;
  warnings_zh: string[];
}

export interface TensorDetailDTO {
  model_id: string;
  name: string;
  shape: (number | string)[];
  dtype: string;
  shape_source: ShapeSource;
  is_initializer: boolean;
  element_count: number | null;
  memory_bytes: number | null;
  producer_node_id: string | null;
  producer_display: string;
  consumer_node_ids: string[];
  consumer_displays: string[];
  preview_values?: (number | boolean | string)[] | null;
}

export interface TeachingSubstitution {
  item: string;
  original: string;
  adapted: string;
  reason_zh: string;
}

export interface TeachingAdaptationDTO {
  can_teach: boolean;
  can_preserve_semantics: boolean;
  reason_zh: string;
  downscaled: boolean;
  substitutions: TeachingSubstitution[];
  simulation?: SimulationResult | null;
}

export interface SampleModelItem {
  name: string;
  filename: string;
  size_bytes: number;
}
