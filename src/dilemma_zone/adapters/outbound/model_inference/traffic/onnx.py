"""신호등 검출 ONNX의 전·후처리를 모델 포트에 연결한다."""

from typing import Any

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    SignalDetection,
    TrafficResult,
)

from ...common.onnx_bundle import OnnxBackend, load_bundle, rgb_array
from ._target import SignalTargetTracker

__all__ = ["SignalDetection", "TrafficResult", "TrafficModelAdapter", "build"]


class TrafficModelAdapter:
    def __init__(
        self, context: AdapterContext, *, backend: OnnxBackend = "cpu"
    ) -> None:
        if context.model_id is None:
            raise ValueError("신호등 어댑터에 모델 역할이 필요합니다")
        origin = context.options.get("input_crop_origin")
        self._crop_origin: tuple[int, int] | None = None
        if origin is not None:
            if not isinstance(origin, (list, tuple)) or len(origin) != 2 or any(
                type(v) is not int or v < 0 for v in origin
            ):
                raise ValueError(
                    "traffic.input_crop_origin requires two nonnegative pixel coordinates [x, y]"
                )
            self._crop_origin = (origin[0], origin[1])
        self._model_id = context.model_id
        self._session, self._helper, self._version = load_bundle(
            context, "traffic_v2_onnx_utils", backend=backend
        )
        self._tracker = SignalTargetTracker(
            context.signal_target,
            replay_yellow_duration_s=context.replay_approach.yellow_duration_s
            if context.replay_approach
            else None,
        )

    def input_region(self, width: int, height: int) -> tuple[int, int, int, int]:
        if self._crop_origin is None:
            crop_h = round(height * self._helper.CROP_XYXY[3] / self._helper.SOURCE_WH[1])
            return 0, 0, width, crop_h
        x, y = self._crop_origin
        input_w, input_h = self._helper.INPUT_WH
        if x + input_w > width or y + input_h > height:
            raise ValueError(
                f"traffic.input_crop_origin {self._crop_origin} with crop "
                f"{input_w}x{input_h} exceeds frame {width}x{height}"
            )
        return x, y, x + input_w, y + input_h

    def _prepare_input(self, model_input: ModelInput) -> tuple[Any, tuple[float, float]]:
        import cv2
        import numpy as np

        rgb = rgb_array(model_input)
        height, width = rgb.shape[:2]
        input_w, input_h = self._helper.INPUT_WH
        x0, y0, x1, y1 = self.input_region(width, height)
        small = rgb[y0:y1, x0:x1]
        crop_h, crop_w = small.shape[:2]
        if (crop_w, crop_h) != (input_w, input_h):
            small = cv2.resize(small, (input_w, input_h), interpolation=cv2.INTER_AREA)
        tensor = np.ascontiguousarray(small[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        return tensor, (crop_w / input_w, crop_h / input_h)

    def infer(self, model_input: ModelInput) -> TrafficResult:
        tensor, scale = self._prepare_input(model_input)
        return self.infer_prepared(model_input, tensor, scale)

    def infer_prepared(
        self, model_input: ModelInput, tensor: Any, scale: tuple[float, float]
    ) -> TrafficResult:
        outputs = self._session.run(list(self._helper.OUTPUT_NAMES), {"images": tensor})
        boxes, scores, labels = self._helper.decode(outputs)
        if self._crop_origin is None:
            boxes = self._helper.to_original(boxes, scale)
        else:
            x, y = self._crop_origin
            boxes = boxes + (x, y, x, y)
        detections = tuple(
            SignalDetection(
                box_xyxy=(float(x0), float(y0), float(x1), float(y1)),
                score=float(score),
                label=self._helper.CLASSES[int(label)],
            )
            for (x0, y0, x1, y1), score, label in zip(
                boxes, scores, labels, strict=True
            )
        )
        meta = model_input.frame.meta
        observations = self._tracker.observe(model_input, detections)
        return TrafficResult(
            model_id=self._model_id,
            model_version=self._version,
            input_sequence=model_input.sequence,
            frame_id=meta.record_id,
            input_at=meta.aligned_at or meta.source_at,
            observations=observations,
            detections=detections,
            target_index=self._tracker.target_index,
            light_tracks=self._tracker.light_tracks,
        )


build = TrafficModelAdapter
