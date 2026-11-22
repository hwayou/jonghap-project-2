"""배포 모델과 함께 제공된 전·후처리 및 CPU 세션을 불러온다."""

from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.model_inference.dto import ModelInput


def model_path(context: AdapterContext) -> Path:
    model = context.options.get("model_path")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"[models].{context.model_id}에 ONNX 경로가 필요합니다")
    path = context.config_dir / Path(model).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"ONNX 파일을 찾을 수 없습니다: {path}")
    return path


def cpu_session(path: Path) -> Any:
    ort = import_module("onnxruntime")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def load_bundle(
    context: AdapterContext, helper: str
) -> tuple[Any, ModuleType, str]:
    path = model_path(context)
    helper_path = path.parent.parent / f"{helper}.py"
    spec = spec_from_file_location(helper, helper_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"모델 전·후처리를 불러올 수 없습니다: {helper_path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return cpu_session(path), module, f"{path.stem}-onnx-cpu"


def rgb_image(request: ModelInput) -> Any:
    rgb = request.frame.rgb
    if rgb.encoding != "rgb8":
        raise ValueError(f"expected rgb8, got {rgb.encoding}")
    image = import_module("PIL.Image")
    return image.frombytes("RGB", (rgb.width, rgb.height), rgb.data)
