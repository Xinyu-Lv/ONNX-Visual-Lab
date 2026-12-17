"""Base class for all visualizable ONNX operators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..core.types import (
    ExplainPayload,
    NodeDetailDTO,
    OperatorMetadata,
    SimulationResult,
    TeachingAdaptationDTO,
    TensorData,
    TraceMap,
    ValidationResult,
    AnimationStep,
)


class BaseOperator(ABC):
    """Modular operator interface separating schema, validation, computation, steps, and explanation."""

    @abstractmethod
    def metadata(self) -> OperatorMetadata:
        """Return operator metadata, attribute schemas, presets, and view hints."""

    @abstractmethod
    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        """Return (inputs, attrs, opset) for the requested preset (or default preset)."""

    @abstractmethod
    def validate(
        self,
        inputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> ValidationResult:
        """Validate inputs and attributes with field-level Chinese error messages."""

    @abstractmethod
    def infer_shape(
        self,
        inputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> dict[str, Any]:
        """Return inferred output shapes and human-readable derivation summary."""

    @abstractmethod
    def compute(
        self,
        inputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> list[TensorData]:
        """Compute exact numerical outputs."""

    @abstractmethod
    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        """Generate (steps, trace_map, truncated, truncation_note_zh, extra)."""

    @abstractmethod
    def explain(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> ExplainPayload:
        """Generate bilingual formulas, shape derivation, code snippets, and deployment notes."""

    def simulate(
        self,
        inputs: list[TensorData] | None = None,
        attrs: dict[str, Any] | None = None,
        opset: int | None = None,
        preset_id: str | None = None,
    ) -> SimulationResult:
        """Run validation -> shape inference -> compute -> step generation -> explanation."""
        meta = self.metadata()
        def_inputs, def_attrs, def_opset = self.default_inputs(preset_id)

        eff_inputs = inputs if inputs is not None else def_inputs
        eff_attrs = {**def_attrs, **(attrs or {})}
        eff_opset = opset if opset is not None else def_opset

        val = self.validate(eff_inputs, eff_attrs, eff_opset)
        if not val.valid:
            return SimulationResult(
                op_type=meta.op_type,
                metadata=meta,
                valid=False,
                errors=val.errors,
                opset=eff_opset,
                preset_id=preset_id,
                attrs=eff_attrs,
                inputs=eff_inputs,
                outputs=[],
                shape_info={},
                steps=[],
                total_steps_estimated=0,
                truncated=False,
                truncation_note_zh="",
                trace_map=TraceMap(),
                explain=None,
                extra={},
            )

        shape_info = self.infer_shape(eff_inputs, eff_attrs, eff_opset)
        outputs = self.compute(eff_inputs, eff_attrs, eff_opset)
        steps, trace_map, truncated, trunc_note, extra = self.generate_steps(
            eff_inputs, outputs, eff_attrs, eff_opset
        )
        explain_payload = self.explain(eff_inputs, outputs, eff_attrs, eff_opset)

        return SimulationResult(
            op_type=meta.op_type,
            metadata=meta,
            valid=True,
            errors=[],
            opset=eff_opset,
            preset_id=preset_id,
            attrs=eff_attrs,
            inputs=eff_inputs,
            outputs=outputs,
            shape_info=shape_info,
            steps=steps,
            total_steps_estimated=extra.get("total_steps_estimated", len(steps)),
            truncated=truncated,
            truncation_note_zh=trunc_note,
            trace_map=trace_map,
            explain=explain_payload,
            extra=extra,
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        """Default teaching adapter for a real ONNX node; operators override for tailored downscaling."""
        sim = self.simulate()
        return TeachingAdaptationDTO(
            can_teach=True,
            can_preserve_semantics=True,
            reason_zh="已加载该算子的标准可演示教学实例。",
            downscaled=False,
            substitutions=[],
            simulation=sim,
        )
