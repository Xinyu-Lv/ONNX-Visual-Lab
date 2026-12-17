# 新增算子开发指南（ADDING_OPERATORS）

ONNX Visual Lab 采用完全模块化的后端算子插件架构：新增一个可交互动画演示算子，只需编写**1 个算子模块文件**并添加 **1 行注册导入**，前端 UI（参数编辑面板、步骤播放器、双向追踪表格、公式展示与模型节点适配）会自动根据后端返回的数据驱动渲染，**无需修改前端代码**。

## 接口规范 (`BaseOperator`)

每个算子继承 `backend/app/operators/base.py` 中的 `BaseOperator` 并使用 `@register_operator` 装饰器注册：

1. `metadata() -> OperatorMetadata`：定义 `op_type`、中文名、别名、分类、属性 `AttrSchema`（类型/默认值/选项/范围）、预设案例 `PresetInfo` 和视图提示 `view_hints`。
2. `default_inputs(preset_id) -> (inputs, attrs, opset)`：提供默认及预设的小规模可复现输入张量与属性。
3. `validate(inputs, attrs, opset) -> ValidationResult`：校验张量维度、数据类型、属性合法性，并在对应 `field` 返回清晰的中文原因与修改建议。
4. `infer_shape(inputs, attrs, opset) -> dict`：推导输出 Shape 与中文推导说明。
5. `compute(inputs, attrs, opset) -> list[TensorData]`：执行与 ONNX Runtime 等价的精确数值计算。
6. `generate_steps(inputs, outputs, attrs, opset)`：生成 `(steps, trace_map, truncated, trunc_note, extra)`。动画播放时的累计写入与前后跳转完全由 `steps[0..k]` 的 `writes` 推导。
7. `explain(inputs, outputs, attrs, opset) -> ExplainPayload`：提供中文原理、KaTeX 公式、NumPy/PyTorch/C++ 参考代码、文档链接及端侧部署提示。
8. `adapt_from_node(node_detail) -> TeachingAdaptationDTO`（可选覆盖）：在模型分析模式点击真实节点时，将其按语义缩小为可演示的小例子并列明替换项。

## 最小模板

新建 `backend/app/operators/my_op.py`：

```python
from __future__ import annotations
from typing import Any
import numpy as np

from ..core.registry import register_operator
from ..core.tensor_utils import ndarray_to_tensor_data, tensor_data_to_ndarray
from ..core.types import (
    AnimationStep, ExplainPayload, OperatorMetadata, ParamStats,
    PresetInfo, StepHighlight, StepWrite, TensorData, TraceMap, ValidationResult,
)
from .base import BaseOperator

@register_operator
class MyOpOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="Relu",
            zh_name="线性整流激活",
            aliases=["relu"],
            categories=["激活"],
            summary_zh="逐元素计算 max(0, x)。",
            support_status="demo",
            default_opset=14,
            presets=[PresetInfo(id="default", name_zh="默认示例", description_zh="包含正负数")],
        )
    # 实现 default_inputs / validate / infer_shape / compute / generate_steps / explain ...
```

## 注册与验证

1. 在 `backend/app/operators/__init__.py` 中导入 `my_op`。
2. 在 `backend/app/core/operator_catalog_zh.py` 确认其中文名、别名和分类已收录。
3. 在 `backend/tests/test_ort_parity.py` 中补充 `onnxruntime.InferenceSession` 对照测试与中间步骤回退测试，运行 `.venv/bin/pytest -v` 通过即可。
