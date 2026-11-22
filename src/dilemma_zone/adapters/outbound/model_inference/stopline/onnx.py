"""정지선 분할 ONNX의 전·후처리를 모델 포트에 연결한다."""

from dataclasses import dataclass, field

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    ModelResult,
    PerceptionObservations,
)

from ...common.onnx_bundle import load_bundle, rgb_image


@dataclass(frozen=True, slots=True, kw_only=True)
class StopLineResult(ModelResult):
    mask: bytes = field(repr=False)
    width: int
    height: int


class StopLineModelAdapter:
    def __init__(self, context: AdapterContext) -> None:
        if context.model_id is None:
            raise ValueError("정지선 어댑터에 모델 역할이 필요합니다")
        self._model_id = context.model_id
        self._session, self._helper, self._version = load_bundle(
            context, "stopline71621_onnx_utils"
        )
        self._input_name = self._session.get_inputs()[0].name

    def infer(self, model_input: ModelInput) -> StopLineResult:
        tensor, _ = self._helper.preprocess(rgb_image(model_input))
        logits = self._session.run(None, {self._input_name: tensor})[0]
        mask = self._helper.postprocess(logits)
        meta = model_input.frame.meta
        return StopLineResult(
            model_id=self._model_id,
            model_version=self._version,
            input_sequence=model_input.sequence,
            frame_id=meta.record_id,
            input_at=meta.aligned_at or meta.source_at,
            observations=PerceptionObservations(),
            mask=mask.tobytes(),
            width=int(mask.shape[1]),
            height=int(mask.shape[0]),
        )


build = StopLineModelAdapter
