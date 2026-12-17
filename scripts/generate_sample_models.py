"""Generate sample ONNX models for ONNX Visual Lab testing and learning."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference
from onnx.external_data_helper import convert_model_to_external_data

ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "sample_models"


def build_teaching_depth_to_space(out_dir: Path) -> Path:
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 2, 2])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 4, 4])
    node = helper.make_node(
        "DepthToSpace",
        inputs=["X"],
        outputs=["Y"],
        name="pixel_shuffle_dcr",
        blocksize=2,
        mode="DCR",
    )
    graph = helper.make_graph([node], "teaching_depth_to_space", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    dest = out_dir / "teaching_depth_to_space.onnx"
    onnx.save(model, str(dest))
    return dest


def build_multi_node_upsample_block(out_dir: Path) -> Path:
    """Multi-node ONNX model exercising all 10 Phase-1 operators, duplicate names, and unnamed nodes."""
    x = helper.make_tensor_value_info("input_feat", TensorProto.FLOAT, [1, 2, 4, 4])
    y = helper.make_tensor_value_info("output_scores", TensorProto.INT8, [1, 2, 4])

    # Initializers
    w1 = numpy_helper.from_array(np.ones((4, 2, 3, 3), dtype=np.float32) * 0.25, name="conv1_w")
    b1 = numpy_helper.from_array(np.array([0.1, -0.1, 0.2, 0.0], dtype=np.float32), name="conv1_b")
    w2 = numpy_helper.from_array(np.ones((4, 4, 1, 1), dtype=np.float32) * 0.5, name="conv2_w")
    clip_min = numpy_helper.from_array(np.array(-4.0, dtype=np.float32), name="clip_min")
    clip_max = numpy_helper.from_array(np.array(5.0, dtype=np.float32), name="clip_max")
    deconv_w = numpy_helper.from_array(np.ones((1, 4, 2, 2), dtype=np.float32) * 0.5, name="deconv_w")
    reshape_shape = numpy_helper.from_array(np.array([1, 4, 4, 4], dtype=np.int64), name="reshape_target")
    proj_w = numpy_helper.from_array(np.arange(1, 17, dtype=np.float32).reshape(1, 4, 4) * 0.1, name="proj_w")
    proj_shape = numpy_helper.from_array(np.array([1, 16, 4], dtype=np.int64), name="proj_shape")
    proj_w2 = numpy_helper.from_array(np.ones((1, 4, 4), dtype=np.float32) * 0.25, name="proj_w2")
    # Wait: let's keep shapes completely valid & checkable with onnx.checker and ORT!

    # Pipeline:
    # input_feat [1,2,4,4]
    # -> Conv (name="shared_conv") [1,4,4,4] (pads=[1,1,1,1])
    # -> Clip [-4, 5] [1,4,4,4]
    # -> Conv (unnamed!) [1,4,4,4]
    # -> DepthToSpace (bs=2, DCR) [1,1,8,8]
    # -> SpaceToDepth (bs=2) [1,4,4,4]
    # -> ConvTranspose (w=[4,1,2,2], stride=2) [1,1,8,8]
    # -> Reshape -> [1, 4, 4, 4]  Wait: [1,1,8,8]=64 -> [1,4,4,4]
    # -> Transpose (perm=[0,2,3,1]) [1,4,4,4]
    # -> Exp [1,4,4,4]
    # -> Reshape -> [1, 16, 4] -> wait: let's do Reshape [1, 4, 16] x MatMul [1, 16, 2] -> [1, 4, 2] -> Transpose [0,2,1] -> [1,2,4] -> Cast INT8!
    deconv_w_valid = numpy_helper.from_array(np.ones((4, 1, 2, 2), dtype=np.float32) * 0.5, name="deconv_w")
    reshape1_target = numpy_helper.from_array(np.array([1, 4, 4, 4], dtype=np.int64), name="reshape1_target")
    reshape2_target = numpy_helper.from_array(np.array([1, 4, 16], dtype=np.int64), name="reshape2_target")
    mm_weight = numpy_helper.from_array(np.ones((1, 16, 2), dtype=np.float32) * 0.1, name="mm_weight")

    nodes = [
        helper.make_node("Conv", ["input_feat", "conv1_w", "conv1_b"], ["c1_out"], name="shared_conv", pads=[1, 1, 1, 1]),
        helper.make_node("Clip", ["c1_out", "clip_min", "clip_max"], ["clip_out"], name="range_clip"),
        # Intentionally unnamed second Conv + duplicate-named third Conv to test search & unique selection
        helper.make_node("Conv", ["clip_out", "conv2_w"], ["c2_out"], name="", pads=[0, 0, 0, 0]),
        helper.make_node("DepthToSpace", ["c2_out"], ["d2s_out"], name="upsample_pixel_shuffle", blocksize=2, mode="DCR"),
        helper.make_node("SpaceToDepth", ["d2s_out"], ["s2d_out"], name="repack_s2d", blocksize=2),
        helper.make_node("ConvTranspose", ["s2d_out", "deconv_w"], ["deconv_out"], name="shared_conv", strides=[2, 2]),
        helper.make_node("Reshape", ["deconv_out", "reshape1_target"], ["r1_out"], name="flatten_spatial"),
        helper.make_node("Transpose", ["r1_out"], ["t1_out"], name="nchw_to_nhwc", perm=[0, 2, 3, 1]),
        helper.make_node("Exp", ["t1_out"], ["exp_out"], name="activation_exp"),
        helper.make_node("Reshape", ["exp_out", "reshape2_target"], ["r2_out"], name="to_matrix"),
        helper.make_node("MatMul", ["r2_out", "mm_weight"], ["mm_out"], name="linear_proj"),
        helper.make_node("Transpose", ["mm_out"], ["t2_out"], name="", perm=[0, 2, 1]),
        helper.make_node("Cast", ["t2_out"], ["output_scores"], name="quant_cast_preview", to=TensorProto.INT8),
    ]

    graph = helper.make_graph(
        nodes,
        "multi_node_upsample_block",
        [x],
        [y],
        initializer=[
            w1, b1, w2, clip_min, clip_max, deconv_w_valid,
            reshape1_target, reshape2_target, mm_weight,
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    dest = out_dir / "multi_node_upsample_block.onnx"
    onnx.save(model, str(dest))
    return dest


def build_external_data_demo(out_dir: Path) -> Path:
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 8, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 8, 8, 8])
    w = numpy_helper.from_array(np.ones((8, 4, 3, 3), dtype=np.float32) * 0.1, name="ext_conv_w")
    b = numpy_helper.from_array(np.zeros((8,), dtype=np.float32), name="ext_conv_b")
    node = helper.make_node("Conv", ["X", "ext_conv_w", "ext_conv_b"], ["Y"], name="ext_conv", pads=[1, 1, 1, 1])
    graph = helper.make_graph([node], "external_data_demo", [x], [y], initializer=[w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    model = shape_inference.infer_shapes(model)

    dest = out_dir / "external_data_demo.onnx"
    data_file = "external_data_demo.onnx.data"
    # Clean previous data file if exists
    if (out_dir / data_file).exists():
        (out_dir / data_file).unlink()

    convert_model_to_external_data(
        model,
        all_tensors_to_one_file=True,
        location=data_file,
        size_threshold=0,
        convert_attribute=False,
    )
    onnx.save(model, str(dest))
    return dest


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    p1 = build_teaching_depth_to_space(SAMPLES_DIR)
    p2 = build_multi_node_upsample_block(SAMPLES_DIR)
    p3 = build_external_data_demo(SAMPLES_DIR)
    print("Generated sample models:")
    for p in (p1, p2, p3):
        print(f" - {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
