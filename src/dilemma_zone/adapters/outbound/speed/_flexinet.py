"""FlexiNet nuImages L1으로 2 Hz 영상 구간의 중심 시각 속력을 추정한다."""

from collections.abc import Callable
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.camera.dto import RgbImage
from dilemma_zone.application.ports.common.dto import Observation, ObservationMeta
from dilemma_zone.application.ports.speed.dto import (
    CenterFrameSpeed,
    SpeedEstimationInput,
    SpeedWindowSpec,
)

from ..common.onnx_bundle import (
    OnnxBackend,
    create_session,
    load_model_helper,
    model_path,
)


class FlexiNetSpeed:
    window = SpeedWindowSpec(radius=6, period_ns=500_000_000)

    def __init__(
        self, context: AdapterContext, *, backend: OnnxBackend = "cpu"
    ) -> None:
        self._clock = context.clock
        path = model_path(context)
        self._provider = f"flexinet-{path.stem}"
        if backend == "tidl":
            self._provider += "-tidl"
        self._session = create_session(context, path, backend)
        self._predict = self._predictor(self._session, path)
        self._image = import_module("PIL.Image")
        self._np = import_module("numpy")
        helper_path = path.parent.parent / "nuimages_l1_onnx_utils.py"
        self._helper = load_model_helper(helper_path) if helper_path.is_file() else None
        self._samples: dict[ObservationMeta, Any] = {}

    def _predictor(self, session: Any, path: Path) -> Callable[[Any], Any]:
        (model_input,) = session.get_inputs()
        if list(model_input.shape[1:]) != [13, 1, 64, 64]:
            raise ValueError("expected FlexiNet input [batch, 13, 1, 64, 64]")
        return lambda tensor: session.run(None, {model_input.name: tensor})[0]

    def _prepare_sample(self, rgb: RgbImage) -> Any:
        if rgb.encoding != "rgb8":
            raise ValueError(f"expected rgb8, got {rgb.encoding}")
        image = self._image.frombytes("RGB", (rgb.width, rgb.height), rgb.data)
        if self._helper is not None:
            return self._helper.prepare_sample(image)
        # 전·후처리 파일 없이 ONNX 하나만 지정한 기존 배포도 지원한다.
        gray = image.convert("L").resize((64, 64), self._image.Resampling.BILINEAR)
        return self._np.asarray(gray, dtype=self._np.float32) / 127.5 - 1

    def estimate_speed(self, request: SpeedEstimationInput) -> Observation[float]:
        if len(request.frames) != 2 * self.window.radius + 1:
            raise ValueError("FlexiNet requires 13 frames")
        window = {}
        samples = []
        for frame in request.frames:
            sample = self._samples.get(frame.meta)
            if sample is None:
                sample = self._prepare_sample(frame.rgb)
            window[frame.meta] = sample
            samples.append(sample)
        self._samples = window
        tensor = (
            self._helper.prepare_input(samples)
            if self._helper is not None
            else self._np.stack(samples)[None, :, None]
        )
        output = self._predict(tensor)
        meta = request.reference_frame.meta
        return CenterFrameSpeed(
            value=self._helper.decode(output)
            if self._helper is not None
            else float(output.item()),
            lookahead_ns=self.window.radius * self.window.period_ns,
            meta=replace(
                meta,
                provider_id=self._provider,
                record_id=f"speed-{meta.record_id}",
                received_at=self._clock.now(),
            ),
        )
