"""모델 패키지의 전·후처리와 선택한 ONNX 실행 세션을 불러온다."""

import os
from hashlib import file_digest
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.model_inference.dto import ModelInput

type OnnxBackend = Literal["cpu", "tidl"]
TIDL_PROVIDER = "TIDLExecutionProvider"


def model_path(context: AdapterContext) -> Path:
    model = context.options.get("model_path")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"[models].{context.model_id}에 ONNX 경로가 필요합니다")
    path = context.config_dir / Path(model).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"ONNX 파일을 찾을 수 없습니다: {path}")
    return path


def _tidl_options(context: AdapterContext, path: Path) -> dict[str, str]:
    artifacts = path.parent.parent / "artifacts"
    if "artifacts_folder" in context.options:
        folder = context.options["artifacts_folder"]
        if not isinstance(folder, str) or not folder.strip():
            raise ValueError(
                f"[adapter_options.{context.model_id}].artifacts_folder에 디렉터리 경로가 필요합니다"
            )
        artifacts = (context.config_dir / Path(folder).expanduser()).resolve()
    networks = [net for net in artifacts.glob("*_tidl_net.bin") if net.is_file()]
    if not networks:
        raise FileNotFoundError(
            f"{context.model_id}: TIDL 컴파일 산출물을 찾을 수 없습니다: {artifacts}"
        )
    # 같은 모델 폴더에 원본과 보드용 그래프가 함께 있을 때 노드 번호의 오적용을 막는다.
    checksum = artifacts / "model.sha256"
    if checksum.is_file():
        expected = checksum.read_text(encoding="ascii").strip()
        with path.open("rb") as model:
            actual = file_digest(model, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(
                f"{context.model_id}: {path.name}과 TIDL 산출물의 모델 SHA-256이 다릅니다: {artifacts}"
            )
    for net in networks:
        io_pattern = net.name.removesuffix("net.bin") + "io_*.bin"
        if not any(io.is_file() for io in artifacts.glob(io_pattern)):
            raise FileNotFoundError(
                f"{context.model_id}: TIDL I/O 산출물이 필요합니다: {artifacts / io_pattern}"
            )
    provider_options = {"artifacts_folder": str(artifacts)}
    if tools_path := os.environ.get("TIDL_TOOLS_PATH"):
        provider_options["tidl_tools_path"] = tools_path
    return provider_options


def create_session(context: AdapterContext, path: Path, backend: OnnxBackend) -> Any:
    ort = import_module("onnxruntime")
    options = ort.SessionOptions()
    default_threads = (
        1 if backend == "tidl" and context.model_id in ("traffic", "stopline") else 2
    )
    threads = context.options.get("intra_op_num_threads", default_threads)
    if type(threads) is not int or threads < 1:
        raise ValueError("intra_op_num_threads must be a positive integer")
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if backend == "cpu":
        return ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
    if TIDL_PROVIDER not in ort.get_available_providers():
        raise RuntimeError(
            f"{context.model_id}: {TIDL_PROVIDER}를 제공하는 보드 SDK의 ONNX Runtime이 필요합니다"
        )
    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=[TIDL_PROVIDER, "CPUExecutionProvider"],
        provider_options=[_tidl_options(context, path), {}],
    )
    active = session.get_providers()
    if not active or active[0] != TIDL_PROVIDER:
        raise RuntimeError(
            f"{context.model_id}: TIDL 세션 초기화에 실패했습니다. 활성 실행 공급자: {active}"
        )
    # 그래프 안에서 CPU에 배정된 연산은 허용하되, 실행 오류로 세션 전체를 CPU로 재시도하지 않는다.
    session.disable_fallback()
    return session


def load_model_helper(helper_path: Path) -> ModuleType:
    spec = spec_from_file_location(helper_path.stem, helper_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"모델 전·후처리를 불러올 수 없습니다: {helper_path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_bundle(
    context: AdapterContext, helper: str, *, backend: OnnxBackend = "cpu"
) -> tuple[Any, ModuleType, str]:
    path = model_path(context)
    module = load_model_helper(path.parent.parent / f"{helper}.py")
    return create_session(context, path, backend), module, f"{path.stem}-onnx-{backend}"


def rgb_array(request: ModelInput) -> Any:
    """프레임의 불변 RGB 바이트를 복사 없이 HWC 배열로 참조한다."""
    rgb = request.frame.rgb
    if rgb.encoding != "rgb8":
        raise ValueError(f"expected rgb8, got {rgb.encoding}")
    np = import_module("numpy")
    return np.frombuffer(rgb.data, dtype=np.uint8).reshape(rgb.height, rgb.width, 3)
