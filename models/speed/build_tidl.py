"""FlexiNet 원본으로 TDA4VM 배포 ONNX와 TIDL 산출물을 다시 만든다.

TI의 x86 컴파일 환경에서 원본 ONNX, 새 출력 디렉터리, 보정용 영상들을 지정한다.
"""

import argparse
import hashlib
import math
import os
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from nuimages_l1_onnx_utils import prepare_input, prepare_sample
from onnx import helper, numpy_helper
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference
from onnxsim import simplify
from PIL import Image

POINTWISE = "sfe_pointwise_2d"
MODEL_NAME = "nuimages-l1-j721e.onnx"


def prepare_board_model(source):
    model = onnx.load(source)
    for value in (*model.graph.input, *model.graph.output):
        value.type.tensor_type.shape.dim[0].dim_value = 1
    model, valid = simplify(model)
    if not valid:
        raise ValueError("ONNX simplification failed")
    model = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
    graph = model.graph
    (conv,) = (n for n in graph.node if n.name == "/sfe_module/pointwise/Conv")
    weight = next(w for w in graph.initializer if w.name == conv.input[1])
    kernel = numpy_helper.to_array(weight)
    # 이 1×1×1 합성곱은 각 위치의 채널만 혼합한다. T와 H를 붙여도 결과가 같다.
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in graph.value_info
    }
    batch, channels, time, height, width = shapes[conv.input[0]]
    output = shapes[conv.output[0]]
    if tuple(kernel.shape[2:]) != (1, 1, 1) or output != [
        batch,
        kernel.shape[0],
        time,
        height,
        width,
    ]:
        raise ValueError("Unexpected FlexiNet spatial pointwise convolution")
    graph.initializer.extend(
        [
            numpy_helper.from_array(
                np.array([batch, channels, time * height, width], np.int64),
                POINTWISE + "_in_shape",
            ),
            numpy_helper.from_array(
                np.array(output, np.int64), POINTWISE + "_out_shape"
            ),
            numpy_helper.from_array(
                np.ascontiguousarray(kernel[:, :, 0]), POINTWISE + "_weight"
            ),
        ]
    )
    index = next(i for i, node in enumerate(graph.node) if node.name == conv.name)
    nodes = [
        helper.make_node(
            "Reshape",
            [conv.input[0], POINTWISE + "_in_shape"],
            [POINTWISE + "_in"],
            name=POINTWISE + "_fold",
        ),
        helper.make_node(
            "Conv",
            [POINTWISE + "_in", POINTWISE + "_weight", *conv.input[2:]],
            [POINTWISE + "_out"],
            kernel_shape=[1, 1],
            name=POINTWISE,
        ),
        helper.make_node(
            "Reshape",
            [POINTWISE + "_out", POINTWISE + "_out_shape"],
            [conv.output[0]],
            name=POINTWISE + "_unfold",
        ),
    ]
    del graph.node[index]
    for i, node in enumerate(nodes, index):
        graph.node.insert(i, node)
    graph.initializer.remove(weight)
    model = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
    onnx.checker.check_model(model)
    return model


def calibration_windows(videos):
    windows = []
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not math.isfinite(fps) or fps < 2:
                raise ValueError(f"Cannot sample at 2 Hz: {video}")
            samples = []
            frame = 0
            while cap.grab():
                if frame >= math.ceil(len(samples) * fps / 2):
                    ok, bgr = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Cannot decode {video}, frame {frame}")
                    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    samples.append(prepare_sample(rgb))
                frame += 1
        finally:
            cap.release()
        count = len(samples) - 12
        if count > 0:
            for i in np.linspace(0, count - 1, min(5, count), dtype=int):
                windows.append(prepare_input(samples[i : i + 13]))
    if not windows:
        raise ValueError("No calibration clip contains a complete 13-sample window")
    return [
        windows[i]
        for i in np.linspace(0, len(windows) - 1, min(8, len(windows)), dtype=int)
    ]


def compile_bundle(source, destination, videos):
    provider = "TIDLCompilationProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError("TI ONNX Runtime with TIDLCompilationProvider is required")
    samples = calibration_windows(videos)
    model = prepare_board_model(source)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "model").mkdir()
    output = destination / "model" / MODEL_NAME
    onnx.save(model, output)
    artifacts = destination / "artifacts"
    artifacts.mkdir()
    options = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(artifacts.resolve()),
        "tensor_bits": 16,
        "accuracy_level": 1,
        "advanced_options:add_data_convert_ops": 3,
        "advanced_options:calibration_frames": len(samples),
        "advanced_options:calibration_iterations": 5,
        "deny_list:layer_name": ",".join(
            n.name for n in model.graph.node if n.name != POINTWISE
        ),
    }
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        str(output),
        sess_options=session_options,
        providers=[provider, "CPUExecutionProvider"],
        provider_options=[options, {}],
    )
    if session.get_providers()[0] not in (provider, "TIDLExecutionProvider"):
        raise RuntimeError("TIDL compiler initialization failed")
    session.disable_fallback()
    for window in samples:
        session.run(None, {"input": window})
    if not list(artifacts.glob("*_tidl_net.bin")):
        raise RuntimeError("TIDL produced no deployable subgraph")
    (artifacts / "model.sha256").write_text(
        hashlib.sha256(output.read_bytes()).hexdigest() + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    compile_bundle(args.source, args.destination, args.videos)
