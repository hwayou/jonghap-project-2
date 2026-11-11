import json
import unittest
from dataclasses import asdict, replace

from dilemma_zone.dto import (
    AccelerationKind,
    DataOrigin,
    DetectionRef,
    DrivingContextDTO,
    ImageFrameRef,
    ImuBatchDTO,
    ImuSample,
    InputIssue,
    ModelResultMeta,
    MotionEstimateDTO,
    Movement,
    NormalizedBoundingBox,
    NormalizedPoint,
    ProducerRef,
    RecordMeta,
    ResultStatus,
    SampleTime,
    ScalarEstimate,
    SignalColor,
    SignalShape,
    StopLineDetection,
    StopLineResultDTO,
    TimePoint,
    TrafficLightAspect,
    TrafficLightDetection,
    TrafficLightResultDTO,
    Vector3,
)


class DTOContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.meta = RecordMeta(
            session_id="test-session",
            record_id="result-1",
            producer=ProducerRef(producer_id="test", origin=DataOrigin.SYNTHETIC),
            published_at=TimePoint(clock_id="host", ns=200),
        )
        self.time = SampleTime(
            source_at=TimePoint(clock_id="camera", ns=10),
            received_at=TimePoint(clock_id="host", ns=110),
            aligned_at=TimePoint(clock_id="host", ns=100),
        )
        self.frame = ImageFrameRef(
            frame_id="frame-1",
            camera_id="camera-1",
            stream_name="color",
            width_px=1280,
            height_px=720,
            time=self.time,
        )
        self.result_meta = ModelResultMeta(
            record=self.meta,
            frame=self.frame,
            source_record_ids=("image-1",),
            status=ResultStatus.OK,
        )
        self.issue = InputIssue(code="not_estimated", detail="추정값 없음")
        self.missing = ScalarEstimate(value=None, issues=(self.issue,))
        self.line = StopLineDetection(
            detection_id="line-1",
            confidence=None,
            bbox=None,
            polyline=(NormalizedPoint(x=0.1, y=0.7), NormalizedPoint(x=0.9, y=0.7)),
        )

    def test_independent_results_keep_capture_time_and_multiple_signal_aspects(
        self,
    ) -> None:
        line = StopLineResultDTO(meta=self.result_meta, detections=(self.line,))
        light = TrafficLightResultDTO(
            meta=replace(
                self.result_meta,
                record=replace(
                    self.meta,
                    record_id="result-2",
                    published_at=TimePoint(clock_id="host", ns=300),
                ),
            ),
            detections=(
                TrafficLightDetection(
                    detection_id="light-1",
                    confidence=0.9,
                    bbox=NormalizedBoundingBox(
                        x_min=0.1, y_min=0.1, x_max=0.2, y_max=0.2
                    ),
                    aspects=(
                        TrafficLightAspect(
                            shape=SignalShape.CIRCLE, color=SignalColor.RED
                        ),
                        TrafficLightAspect(
                            shape=SignalShape.LEFT_ARROW, color=SignalColor.GREEN
                        ),
                    ),
                ),
            ),
        )
        self.assertNotEqual(
            line.meta.record.published_at, light.meta.record.published_at
        )
        self.assertEqual(line.meta.frame, light.meta.frame)
        self.assertEqual(light.meta.frame.time.aligned_at, self.time.aligned_at)
        self.assertEqual(len(light.detections[0].aspects), 2)

    def test_empty_detection_is_distinct_from_unavailable_or_error(self) -> None:
        self.assertEqual(
            StopLineResultDTO(meta=self.result_meta, detections=()).meta.status, "ok"
        )
        for status in (ResultStatus.UNAVAILABLE, ResultStatus.ERROR):
            with self.subTest(status=status):
                with self.assertRaises(ValueError):
                    replace(self.result_meta, status=status)
                failed = replace(self.result_meta, status=status, issues=(self.issue,))
                self.assertEqual(
                    StopLineResultDTO(meta=failed, detections=()).meta.status, status
                )
                with self.assertRaises(ValueError):
                    StopLineResultDTO(meta=failed, detections=(self.line,))
        with self.assertRaises(ValueError):
            StopLineResultDTO(meta=self.result_meta, detections=(self.line, self.line))

    def test_missing_estimate_keeps_reason_and_does_not_become_zero(self) -> None:
        data = json.loads(
            json.dumps(
                {
                    "speed_mps": asdict(ScalarEstimate(value=0.0)),
                    "distance_to_stop_line_m": asdict(self.missing),
                }
            )
        )
        self.assertEqual(data["speed_mps"]["value"], 0)
        self.assertIsNone(data["distance_to_stop_line_m"]["value"])
        self.assertTrue(data["distance_to_stop_line_m"]["issues"])
        with self.assertRaises(ValueError):
            ScalarEstimate(value=None)

    def test_reject_nonfinite_estimates_and_invalid_confidence(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ScalarEstimate(value=value)
        for confidence in (-0.1, 1.1, float("nan")):
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                ScalarEstimate(value=0, confidence=confidence)

    def test_reject_invalid_image_geometry(self) -> None:
        for coords in (
            (-0.1, 0.0, 0.5, 0.5),
            (0.0, 0.0, 1.1, 0.5),
            (0.5, 0.0, 0.5, 0.5),
        ):
            with self.subTest(coords=coords), self.assertRaises(ValueError):
                NormalizedBoundingBox(
                    x_min=coords[0], y_min=coords[1], x_max=coords[2], y_max=coords[3]
                )
        with self.assertRaises(ValueError):
            replace(self.line, polyline=None)
        with self.assertRaises(ValueError):
            replace(self.line, polyline=(NormalizedPoint(x=0.1, y=0.7),))

    def test_imu_keeps_independent_streams_and_rejects_invalid_order(self) -> None:
        first = ImuSample(time=self.time, value=Vector3(x=0.0, y=-9.8, z=0.0))
        second = replace(
            first,
            time=replace(
                self.time,
                source_at=TimePoint(clock_id="camera", ns=20),
                aligned_at=None,
            ),
        )
        batch = ImuBatchDTO(
            meta=self.meta,
            imu_id="imu-1",
            coordinate_frame_id="imu-optical",
            acceleration_kind=AccelerationKind.SPECIFIC_FORCE,
            acceleration_samples=(first, second),
            gyroscope_samples=(first,),
        )
        self.assertNotEqual(
            len(batch.acceleration_samples), len(batch.gyroscope_samples)
        )
        self.assertIsNone(batch.acceleration_samples[1].time.aligned_at)
        with self.assertRaises(ValueError):
            replace(batch, acceleration_samples=(second, first))
        other_clock = replace(
            second,
            time=replace(
                second.time,
                source_at=TimePoint(clock_id="other-camera", ns=20),
            ),
        )
        with self.assertRaises(ValueError):
            replace(batch, acceleration_samples=(first, other_clock))

    def test_unknown_context_requires_reason(self) -> None:
        context = DrivingContextDTO(
            meta=self.meta,
            reference_at=self.meta.published_at,
            approach_id=None,
            movement=Movement.UNKNOWN,
            traffic_light=None,
            stop_line=None,
            issues=(self.issue,),
        )
        with self.assertRaises(ValueError):
            replace(context, issues=())

    def test_motion_requires_target_for_distance_and_allows_signed_acceleration(
        self,
    ) -> None:
        motion = MotionEstimateDTO(
            meta=self.meta,
            reference_at=self.meta.published_at,
            source_record_ids=("image-1",),
            stop_line=DetectionRef(result_record_id="result-1", detection_id="line-1"),
            speed_mps=ScalarEstimate(value=10),
            forward_acceleration_mps2=ScalarEstimate(value=-1),
            distance_to_stop_line_m=ScalarEstimate(value=20),
            arrival_time_s=self.missing,
        )
        self.assertEqual(motion.forward_acceleration_mps2.value, -1)
        with self.assertRaises(ValueError):
            replace(motion, stop_line=None)
        with self.assertRaises(ValueError):
            replace(motion, speed_mps=ScalarEstimate(value=-1))
        with self.assertRaises(ValueError):
            replace(motion, distance_to_stop_line_m=ScalarEstimate(value=-1))
        with self.assertRaises(ValueError):
            replace(motion, arrival_time_s=ScalarEstimate(value=-1))
        self.assertIsNone(
            replace(
                motion,
                stop_line=None,
                distance_to_stop_line_m=self.missing,
            ).stop_line
        )


if __name__ == "__main__":
    unittest.main()
