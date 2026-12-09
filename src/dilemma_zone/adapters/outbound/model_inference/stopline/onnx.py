"""정지선 분할 ONNX의 전·후처리를 모델 포트에 연결한다."""

from threading import RLock
from typing import Any

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    PerceptionObservations,
    StopLineResult,
)

from ...common.onnx_bundle import OnnxBackend, load_bundle, rgb_array
from ._distance_filter import StopLineDistanceFilter
from ._pixels import StopLineProcessor, input_region
from ._replay import road_observations

__all__ = ["StopLineResult", "StopLineModelAdapter", "build"]


class StopLineModelAdapter:
    def __init__(
        self, context: AdapterContext, *, backend: OnnxBackend = "cpu"
    ) -> None:
        if context.model_id is None:
            raise ValueError("정지선 어댑터에 모델 역할이 필요합니다")
        self._model_id = context.model_id
        self._session, self._helper, self._version = load_bundle(
            context, "stopline71621_onnx_utils", backend=backend
        )
        self._input_name = self._session.get_inputs()[0].name
        self._approach = context.replay_approach
        self._distance_filter = StopLineDistanceFilter()
        self._processor: StopLineProcessor | None = None
        self._lock = RLock()

    def input_region(self, width: int, height: int) -> tuple[int, int, int, int]:
        return input_region(self._helper, width, height)

    def infer(self, model_input: ModelInput) -> StopLineResult:
        frame_rgb = rgb_array(model_input)
        height, width = frame_rgb.shape[:2]
        # 입력 텐서를 채울 때부터 결과를 bytes로 복사할 때까지 세션 버퍼를 소유한다.
        with self._lock:
            processor = self._processor
            if processor is None or processor.frame_size != (width, height):
                processor = StopLineProcessor(self._helper, (width, height))
                self._processor = processor
            tensor = processor.input_tensor(frame_rgb)
            return self.infer_prepared(model_input, processor, tensor)

    def infer_prepared(
        self, model_input: ModelInput, processor: StopLineProcessor, tensor: Any
    ) -> StopLineResult:
        width, height = processor.frame_size
        with self._lock:
            logits = self._session.run(None, {self._input_name: tensor})[0]
            pixels = processor.mask_bytes(logits)
            observations = (
                road_observations(
                    model_input,
                    pixels,
                    width,
                    height,
                    self._approach,
                    pixel_scale=processor.pixel_scale,
                    distance_filter=self._distance_filter,
                )
                if self._approach is not None
                else PerceptionObservations()
            )
        meta = model_input.frame.meta
        return StopLineResult(
            model_id=self._model_id,
            model_version=self._version,
            input_sequence=model_input.sequence,
            frame_id=meta.record_id,
            input_at=meta.aligned_at or meta.source_at,
            observations=observations,
            mask=pixels,
            width=width,
            height=height,
        )


build = StopLineModelAdapter
