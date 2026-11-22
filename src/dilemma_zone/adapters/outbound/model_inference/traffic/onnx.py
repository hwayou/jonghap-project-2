"""신호등 검출 ONNX의 전·후처리를 모델 포트에 연결한다."""

from dataclasses import dataclass
from importlib import import_module

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    ModelResult,
)

from ...common.onnx_bundle import OnnxBackend, load_bundle, rgb_image
from ._target import SignalTargetTracker


@dataclass(frozen=True, slots=True, kw_only=True)
class SignalDetection:
    label: str
    score: float
    box_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True, kw_only=True)
class TrafficResult(ModelResult):
    detections: tuple[SignalDetection, ...]


class TrafficModelAdapter:
    def __init__(
        self, context: AdapterContext, *, backend: OnnxBackend = "cpu"
    ) -> None:
        if context.model_id is None:
            raise ValueError("신호등 어댑터에 모델 역할이 필요합니다")
        self._model_id = context.model_id
        self._session, self._helper, self._version = load_bundle(
            context, "traffic_v2_onnx_utils", backend=backend
        )
        self._np = import_module("numpy")
        self._tracker = SignalTargetTracker(
            context.signal_target,
            replay_yellow_duration_s=context.replay_approach.yellow_duration_s
            if context.replay_approach
            else None,
        )

    def infer(self, model_input: ModelInput) -> TrafficResult:
        bgr = self._np.asarray(rgb_image(model_input))[..., ::-1]
        tensor, scale = self._helper.prepare_input(bgr)
        outputs = self._session.run(list(self._helper.OUTPUT_NAMES), {"images": tensor})
        boxes, scores, labels = self._helper.decode(outputs)
        detections = tuple(
            SignalDetection(
                box_xyxy=(float(x0), float(y0), float(x1), float(y1)),
                score=float(score),
                label=self._helper.CLASSES[int(label)],
            )
            for (x0, y0, x1, y1), score, label in zip(
                self._helper.to_original(boxes, scale), scores, labels, strict=True
            )
        )
        meta = model_input.frame.meta
        return TrafficResult(
            model_id=self._model_id,
            model_version=self._version,
            input_sequence=model_input.sequence,
            frame_id=meta.record_id,
            input_at=meta.aligned_at or meta.source_at,
            observations=self._tracker.observe(model_input, detections),
            detections=detections,
        )


build = TrafficModelAdapter
