"""기존 FlexiNet의 가중치로 2D TIDL 그래프와 최종 회귀 가중치를 생성한다.

TI edgeai-tidl-tools 11_00_06_00 호스트에서 실행한다.
"""

import argparse
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

SOURCE_SHA256 = "e5841a46daed118c08060a7a622e1fb4eea52fb00c4d479da2bb6cb34b15d598"
CALIBRATION_FEATURES = [
    "/cma_block/Abs",
    "/cma_block/relu/Relu",
    "/cma_block/relu_1/Relu",
    "/aft_block/Add",
    "/mfe_module/initial_conv/initial_conv.2/Relu",
    "/mfe_module/temporal_conv1/temporal_conv1.2/Relu",
    "/dig/Concat_2",
]


def export_stages(model, model_path):
    original = {w.name: numpy_helper.to_array(w) for w in model.graph.initializer}
    layers = {node.name: node for node in model.graph.node}
    nodes, constants = [], {}

    def constant(name, data):
        if name not in constants:
            constants[name] = numpy_helper.from_array(np.asarray(data), name)
        return name

    def emit(kind, inputs, output, **attributes):
        nodes.append(
            helper.make_node(kind, inputs, [output], name=output, **attributes)
        )
        return output

    def conv(name, data):
        node = layers[name]
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        kernel = original[node.input[1]]
        if kernel.ndim == 5:
            # [출력, 입력, 시간, 높이, 폭]을 시간 순서로 쌓은 2D 입력에 적용한다.
            kernel = kernel.transpose(0, 2, 1, 3, 4).reshape(
                kernel.shape[0], -1, *kernel.shape[-2:]
            )
        pads = attrs.get("pads", [0] * 4)
        spatial_pads = pads[1:3] + pads[4:6] if len(pads) == 6 else pads
        params = [constant(name + "_w", np.ascontiguousarray(kernel))]
        params.extend(constant(b, original[b]) for b in node.input[2:])
        return emit(
            "Conv",
            [data, *params],
            name,
            group=attrs.get("group", 1),
            kernel_shape=list(kernel.shape[-2:]),
            dilations=attrs.get("dilations", [1, 1])[-2:],
            pads=spatial_pads,
            strides=[1, 1],
        )

    def relu(data):
        return emit("Relu", [data], data + "_relu")

    def center(data, channels):
        return emit(
            "Slice",
            [
                data,
                constant(data + "_start", [channels]),
                constant(data + "_end", [2 * channels]),
                constant("axis", [1]),
            ],
            data + "_center",
        )

    def spatial_mean(data):
        # 32x32 이하의 GlobalAveragePool은 J721E에서 가속된다.
        half = emit(
            "AveragePool", [data], data + "_half", kernel_shape=[2, 2], strides=[2, 2]
        )
        return emit("GlobalAveragePool", [half], data + "_mean")

    first = relu(conv("/cma_block/conv1/Conv", "a"))
    second = relu(conv("/cma_block/conv2/Conv", "b"))
    current = center("c", 64)
    attention = emit(
        "Sigmoid", [conv("/aft_block/attention_conv/Conv", current)], "att"
    )
    transform = relu(conv("/aft_block/feature_transform/Conv", "c"))
    appearance = emit(
        "Add",
        [
            emit("Mul", [attention, transform], "scale"),
            conv("/aft_block/residual/Conv", current),
        ],
        "appearance",
    )

    current = center("d", 128)
    depthwise = conv("/sfe_module/depthwise/Conv", current)
    pointwise = relu(conv("sfe_pointwise_2d", depthwise))
    dilated = relu(conv("/sfe_module/dilated_conv/Conv", pointwise))
    spatial = relu(
        emit("Add", [dilated, conv("/sfe_module/residual/Conv", current)], "spatial")
    )
    motion = relu(conv("/mfe_module/initial_conv/initial_conv.0/Conv", "d"))
    temporal = relu(conv("/mfe_module/temporal_conv1/temporal_conv1.0/Conv", "e"))
    pooled = spatial_mean(
        relu(conv("/mfe_module/temporal_conv2/temporal_conv2.0/Conv", "f"))
    )
    gate = spatial_mean(relu(conv("/dig/gate_network/gate_network.0/Conv", "g")))

    emit(
        "Concat",
        [first, second, appearance, spatial, motion, temporal],
        "features",
        axis=1,
    )
    emit("Concat", [spatial_mean(spatial), pooled, gate], "means", axis=1)
    input_channels = (3, 96, 192, 384, 576, 576, 512)
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, c, 64, 64])
        for name, c in zip("abcdefg", input_channels, strict=True)
    ]
    outputs = [
        helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 864, 64, 64]),
        helper.make_tensor_value_info("means", TensorProto.FLOAT, [1, 768, 1, 1]),
    ]
    graph = helper.make_graph(
        nodes, "FlexiNetStages", inputs, outputs, list(constants.values())
    )
    result = helper.make_model(graph, opset_imports=model.opset_import)
    result.ir_version = model.ir_version
    result = onnx.shape_inference.infer_shapes(result, strict_mode=True)
    onnx.checker.check_model(result)
    onnx.save(result, model_path)

    head = {}
    for name, key in (
        ("/dig/gate_network/gate_network.4/Conv", "gate"),
        ("/fc/fc.0/Gemm", "fc0"),
        ("/fc/fc.3/Gemm", "fc3"),
    ):
        weight, bias = (original[x] for x in layers[name].input[1:])
        head[key + "_w"] = weight.reshape(weight.shape[:2])
        head[key + "_b"] = bias
    np.savez(model_path.with_suffix(".npz"), **head)


def read_window(video):
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps < 2:
            raise ValueError(f"cannot sample video at 2 Hz: {video}")
        samples = []
        index = 0
        while len(samples) < 13 and capture.grab():
            if index >= round(len(samples) * fps / 2):
                ok, bgr = capture.retrieve()
                if not ok:
                    raise ValueError(f"cannot decode frame {index} of {video}")
                rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                gray = rgb.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
                samples.append(np.asarray(gray, np.float32) / 127.5 - 1)
            index += 1
        if len(samples) != 13:
            raise ValueError(f"need 13 complete samples: {video}")
        return np.stack(samples)[None, :, None]
    finally:
        capture.release()


def compile_model(source, destination, videos):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("expected the fixed nuimages-l1-j721e.onnx model")
    if len(videos) != 8:
        raise ValueError("supply the eight calibration videos in sample01–08 order")
    destination.mkdir(parents=True, exist_ok=False)
    model_dir = destination / "model"
    model_dir.mkdir()
    artifacts = destination / "artifacts"
    artifacts.mkdir()
    model_path = model_dir / "flexinet-stages.onnx"
    model = onnx.load(source)
    export_stages(model, model_path)
    feature_names = [name + "_output_0" for name in CALIBRATION_FEATURES]
    del model.graph.output[:]
    model.graph.output.extend(
        helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
        for name in feature_names
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    reference = ort.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    provider = "TIDLCompilationProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError("TI ONNX Runtime with TIDLCompilationProvider is required")
    config = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(artifacts.resolve()),
        "tensor_bits": 16,
        "accuracy_level": 1,
        "advanced_options:add_data_convert_ops": 3,
        "advanced_options:calibration_frames": len(videos),
        "advanced_options:calibration_iterations": 2,
    }
    target = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=[provider, "CPUExecutionProvider"],
        provider_options=[config, {}],
    )
    target.disable_fallback()
    for index, video in enumerate(videos):
        features = reference.run(feature_names, {"input": read_window(video)})
        t = 3 + index
        inputs = {}
        for stage, feature in zip("abcdefg", features, strict=True):
            if stage == "g":
                data = feature[:, :, t]
            else:
                start = t - (2 if stage == "a" else 1)
                data = (
                    feature[:, :, start : start + 3]
                    .transpose(0, 2, 1, 3, 4)
                    .reshape(1, -1, 64, 64)
                )
            inputs[stage] = np.ascontiguousarray(data)
        target.run(None, inputs)
    if not list(artifacts.glob("*_tidl_net.bin")):
        raise RuntimeError("TIDL did not produce a deployable graph")
    (artifacts / "model.sha256").write_text(
        hashlib.sha256(model_path.read_bytes()).hexdigest() + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    compile_model(args.source, args.destination, args.videos)
