"""정지선 분할 ONNX의 전·후처리를 모델 포트에 연결한다."""


from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    PerceptionObservations,
    StopLineResult,
)

from ...common.onnx_bundle import OnnxBackend, load_bundle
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

        import numpy as np

        h = self._helper

        # Precompute normalization LUT
        values = np.arange(
            256, dtype=np.float32
        ).reshape(256, 1, 1)

        self._norm_lut = np.ascontiguousarray(
            (values / np.float32(255.0)
             - h.MEAN.reshape(1, 1, 3))
            / h.STD.reshape(1, 1, 3)
        )

        # Allocate input tensor once
        w, height = h.INPUT_WH

        self._tensor = np.empty(
            (1, 3, height, w), dtype=np.float32
        )

        pad = self._norm_lut[
            np.asarray(h.PAD_RGB, dtype=np.uint8),
            0,
            np.arange(3)
        ]

        self._tensor[:] = pad.reshape(1, 3, 1, 1)


    def infer(self, model_input: ModelInput) -> StopLineResult:
        import numpy as np
        import cv2

        rgb = model_input.frame.rgb
        h = self._helper

        if rgb.encoding != "rgb8":
            raise ValueError("Expected rgb8")

        if (rgb.width, rgb.height) != h.ORIGINAL_WH:
            raise ValueError("Unexpected frame size")

        frame = np.frombuffer(
            rgb.data, dtype=np.uint8
        ).reshape(rgb.height, rgb.width, 3)

        x0, y0, x1, y1 = h.CROP_XYXY
        roi = frame[y0:y1, x0:x1]

        small = cv2.resize(
            roi, h.CONTENT_WH,
            interpolation=cv2.INTER_AREA
        )


        tensor = self._tensor

        channels = cv2.split(small)

        ch, cw = small.shape[:2]

        for i in range(3):
            lut = np.ascontiguousarray(
                self._norm_lut[:, 0, i]
            )
            dst = tensor[0, i, :ch, :cw]

            cv2.LUT(channels[i], lut, dst=dst)

        if not getattr(self, "_lut_verified", False):
            ref = cv2.LUT(small, self._norm_lut)
            np.testing.assert_array_equal(
                tensor[0, :, :ch, :cw],
                ref.transpose(2, 0, 1)
            )
            self._lut_verified = True

        logits = self._session.run(None, {self._input_name: tensor})[0]
        if logits.shape != (1, h.NUM_CLASSES,
                            h.INPUT_WH[1], h.INPUT_WH[0]):
            raise ValueError("Unexpected logits shape")

        if not np.isfinite(logits).all():
            raise ValueError("Non-finite logits")

        cw, ch = h.CONTENT_WH

        a, b, c = logits[0, :, :ch, :cw]

        classes = (b > a).astype(np.uint8)

        np.copyto(
            classes,
            np.uint8(2),
            where=c > np.maximum(a, b)
        )

        # Verify equivalence on the first inference
        if not getattr(self, "_class_mask_verified", False):
            np.testing.assert_array_equal(
                classes, h.class_mask(logits)
            )
            self._class_mask_verified = True

        x0, y0, x1, y1 = h.CROP_XYXY

        if not hasattr(self, "_full_mask"):
            w, height = h.ORIGINAL_WH
            self._full_mask = np.zeros(
                (height, w), dtype=np.uint8
            )

            # Verify resize coordinate equivalence
            cw, ch = h.CONTENT_WH
            yy, xx = np.indices((ch, cw))

            self._fast_restore = True

            for probe in (xx, yy):
                probe = (probe % 251).astype(np.uint8)
                ref = h.to_original(probe)

                test = cv2.resize(
                    probe, (x1-x0, y1-y0),
                    interpolation=cv2.INTER_NEAREST_EXACT
                )

                if not np.array_equal(
                    test, ref[y0:y1, x0:x1]
                ):
                    self._fast_restore = False


        if self._fast_restore:
            mask = self._full_mask

            cv2.resize(
                classes,
                (x1-x0, y1-y0),
                dst=mask[y0:y1, x0:x1],
                interpolation=cv2.INTER_NEAREST_EXACT
            )
        else:
            mask = h.to_original(classes)

        meta = model_input.frame.meta
        pixels = mask.tobytes()
        height, width = map(int, mask.shape)
        # TODO: 실물 입력에서는 선택한 차로의 정지선 마스크와 정렬된 frame.depth로
        # 정지선까지의 거리(m)를 구한다. 무효 깊이(0)와 보정값, 차량 앞단 기준을 반영한다.
        result = StopLineResult(
            model_id=self._model_id,
            model_version=self._version,
            input_sequence=model_input.sequence,
            frame_id=meta.record_id,
            input_at=meta.aligned_at or meta.source_at,
            observations=road_observations(
                model_input, pixels, width, height, self._approach
            )
            if self._approach is not None and meta.origin == "replay"
            else PerceptionObservations(),
            mask=pixels,
            width=width,
            height=height,
        )
        return result


build = StopLineModelAdapter
