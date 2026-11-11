"""실제 측정값이 아닌 #49 시험용 DTO와 JSONL을 생성한다."""

import json
from dataclasses import asdict

from dilemma_zone.contracts import (
    AccelerationKind,
    DataOrigin,
    DetectionRef,
    DrivingContextDTO,
    ImageFrameDTO,
    ImageFrameRef,
    ImuBatchDTO,
    ImuSample,
    InputIssue,
    IssueCode,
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

InputDTO = (
    ImageFrameDTO
    | ImuBatchDTO
    | TrafficLightResultDTO
    | StopLineResultDTO
    | DrivingContextDTO
    | MotionEstimateDTO
)


def host_time(ns: int) -> TimePoint:
    return TimePoint(clock_id="demo-session/host-monotonic", ns=ns)


def sample_time(ns: int) -> SampleTime:
    return SampleTime(
        source_at=TimePoint(clock_id="demo-session/camera-hardware", ns=ns - 500_000_000),
        aligned_at=host_time(ns),
        received_at=host_time(ns + 2_000_000),
    )


def meta(record_id: str, producer_id: str, published_ns: int) -> RecordMeta:
    return RecordMeta(
        session_id="demo-session",
        record_id=record_id,
        producer=ProducerRef(
            producer_id=producer_id,
            origin=DataOrigin.SYNTHETIC,
            version="fixture-v1",
            configuration_id="fixture-config-v1",
            calibration_id="fixture-calibration-v1",
        ),
        published_at=host_time(published_ns),
    )


def build_examples() -> tuple[tuple[str, InputDTO], ...]:
    frame = ImageFrameRef(
        frame_id="rgb-000042",
        camera_id="camera-01",
        stream_name="color",
        width_px=1280,
        height_px=720,
        time=sample_time(1_000_000_000),
    )
    image = ImageFrameDTO(
        meta=meta("image-42", "camera-adapter", 1_010_000_000),
        frame=frame,
        image_ref="fixture://rgb-000042",
        pixel_format="rgb8",
    )
    imu = ImuBatchDTO(
        meta=meta("imu-batch-42", "imu-adapter", 1_012_000_000),
        imu_id="camera-01/imu",
        coordinate_frame_id="camera-01/depth-optical",
        acceleration_kind=AccelerationKind.SPECIFIC_FORCE,
        acceleration_samples=tuple(
            ImuSample(time=sample_time(ns), value=Vector3(x=0.0, y=-9.80665, z=0.0))
            for ns in (980_000_000, 1_000_000_000)
        ),
        gyroscope_samples=tuple(
            ImuSample(time=sample_time(ns), value=Vector3(x=0.0, y=0.0, z=0.01))
            for ns in (980_000_000, 985_000_000, 990_000_000, 995_000_000, 1_000_000_000)
        ),
    )
    stop_lines = StopLineResultDTO(
        meta=ModelResultMeta(
            record=meta("stop-line-result-42", "stop-line-model", 1_030_000_000),
            frame=frame,
            source_record_ids=("image-42",),
            status=ResultStatus.OK,
        ),
        detections=(
            StopLineDetection(
                detection_id="stop-line-0",
                confidence=0.91,
                bbox=None,
                polyline=(
                    NormalizedPoint(x=0.2, y=0.7),
                    NormalizedPoint(x=0.8, y=0.72),
                ),
            ),
        ),
    )
    traffic_lights = TrafficLightResultDTO(
        meta=ModelResultMeta(
            record=meta("traffic-light-result-42", "traffic-light-model", 1_060_000_000),
            frame=frame,
            source_record_ids=("image-42",),
            status=ResultStatus.OK,
        ),
        detections=(
            TrafficLightDetection(
                detection_id="traffic-light-0",
                bbox=NormalizedBoundingBox(x_min=0.55, y_min=0.1, x_max=0.65, y_max=0.2),
                confidence=0.96,
                aspects=(
                    TrafficLightAspect(
                        shape=SignalShape.CIRCLE, color=SignalColor.RED, confidence=0.94
                    ),
                    TrafficLightAspect(
                        shape=SignalShape.LEFT_ARROW, color=SignalColor.GREEN, confidence=0.92
                    ),
                ),
            ),
        ),
    )
    stop_line_ref = DetectionRef(result_record_id="stop-line-result-42", detection_id="stop-line-0")
    context = DrivingContextDTO(
        meta=meta("context-42", "target-selector", 1_065_000_000),
        reference_at=host_time(1_000_000_000),
        approach_id="approach-01",
        movement=Movement.LEFT,
        traffic_light=DetectionRef(
            result_record_id="traffic-light-result-42", detection_id="traffic-light-0"
        ),
        stop_line=stop_line_ref,
    )
    motion = MotionEstimateDTO(
        meta=meta("motion-42", "mock-motion-estimator", 1_070_000_000),
        reference_at=host_time(1_000_000_000),
        source_record_ids=("image-42", "imu-batch-42", "stop-line-result-42"),
        stop_line=stop_line_ref,
        speed_mps=ScalarEstimate(value=12.0),
        forward_acceleration_mps2=ScalarEstimate(value=-0.4),
        distance_to_stop_line_m=ScalarEstimate(value=24.0),
        arrival_time_s=ScalarEstimate(value=2.0),
    )
    next_frame = ImageFrameRef(
        frame_id="rgb-000043",
        camera_id="camera-01",
        stream_name="color",
        width_px=1280,
        height_px=720,
        time=sample_time(3_000_000_000),
    )
    next_image = ImageFrameDTO(
        meta=meta("image-43", "camera-adapter", 3_010_000_000),
        frame=next_frame,
        image_ref="fixture://rgb-000043",
        pixel_format="rgb8",
    )
    incomplete_imu = ImuBatchDTO(
        meta=meta("imu-batch-43", "imu-adapter", 3_012_000_000),
        imu_id="camera-01/imu",
        coordinate_frame_id="camera-01/depth-optical",
        acceleration_kind=AccelerationKind.SPECIFIC_FORCE,
        acceleration_samples=(),
        gyroscope_samples=(
            ImuSample(
                time=SampleTime(
                    source_at=TimePoint(clock_id="demo-session/camera-hardware", ns=2_500_000_000),
                    received_at=host_time(3_002_000_000),
                    aligned_at=None,
                ),
                value=Vector3(x=0.0, y=0.0, z=0.01),
            ),
        ),
        issues=(
            InputIssue(code=IssueCode.MISSING_SAMPLES, detail="가속도 표본 누락"),
            InputIssue(code=IssueCode.CLOCK_UNMAPPED, detail="공통 시계 대응 미확보"),
        ),
    )
    empty_result = TrafficLightResultDTO(
        meta=ModelResultMeta(
            record=meta("traffic-light-result-43", "traffic-light-model", 3_030_000_000),
            frame=next_frame,
            source_record_ids=("image-43",),
            status=ResultStatus.OK,
        ),
        detections=(),
    )
    failed_result = StopLineResultDTO(
        meta=ModelResultMeta(
            record=meta("stop-line-result-43", "stop-line-model", 3_050_000_000),
            frame=next_frame,
            source_record_ids=("image-43",),
            status=ResultStatus.ERROR,
            issues=(InputIssue(code=IssueCode.MODEL_FAILED, detail="시험용 실행 실패"),),
        ),
        detections=(),
    )
    unknown_context = DrivingContextDTO(
        meta=meta("context-43", "target-selector", 3_060_000_000),
        reference_at=host_time(3_000_000_000),
        approach_id=None,
        movement=Movement.UNKNOWN,
        traffic_light=None,
        stop_line=None,
        issues=(
            InputIssue(code=IssueCode.DIRECTION_UNKNOWN, detail="시험용 진행 방향 누락"),
            InputIssue(code=IssueCode.TARGET_UNKNOWN, detail="적용 대상 선택 불가"),
        ),
    )
    not_estimated = ScalarEstimate(
        value=None,
        issues=(InputIssue(code=IssueCode.NOT_ESTIMATED, detail="시험용 미추정 필드"),),
    )
    incomplete_motion = MotionEstimateDTO(
        meta=meta("motion-43", "mock-motion-estimator", 3_070_000_000),
        reference_at=host_time(3_000_000_000),
        source_record_ids=("image-43", "stop-line-result-43"),
        stop_line=None,
        speed_mps=ScalarEstimate(value=0.0),
        forward_acceleration_mps2=not_estimated,
        distance_to_stop_line_m=not_estimated,
        arrival_time_s=not_estimated,
    )
    return (
        ("image_frame", image),
        ("imu_batch", imu),
        ("stop_line_result", stop_lines),
        ("traffic_light_result", traffic_lights),
        ("driving_context", context),
        ("motion_estimate", motion),
        ("image_frame", next_image),
        ("imu_batch", incomplete_imu),
        ("traffic_light_result", empty_result),
        ("stop_line_result", failed_result),
        ("driving_context", unknown_context),
        ("motion_estimate", incomplete_motion),
    )


def example_jsonl() -> str:
    return "".join(
        json.dumps(
            {"type": kind, "payload": asdict(payload)},
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
        for kind, payload in build_examples()
    )


if __name__ == "__main__":
    print(example_jsonl(), end="")
