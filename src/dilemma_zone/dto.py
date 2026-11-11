"""#49의 입력 DTO. 계약: docs/input-contracts.md."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Literal


class DataOrigin(StrEnum):
    LIVE = "live"
    REPLAY = "replay"
    SYNTHETIC = "synthetic"


class ResultStatus(StrEnum):
    OK = "ok"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class Movement(StrEnum):
    STRAIGHT = "straight"
    LEFT = "left"
    UNKNOWN = "unknown"


class SignalShape(StrEnum):
    CIRCLE = "circle"
    LEFT_ARROW = "left_arrow"
    UNKNOWN = "unknown"


class SignalColor(StrEnum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    OFF = "off"
    UNKNOWN = "unknown"


class AccelerationKind(StrEnum):
    SPECIFIC_FORCE = "specific_force"
    GRAVITY_REMOVED = "gravity_removed"


def _check_unit_interval(*values: float) -> None:
    if any(not isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError("expected finite values between 0 and 1")


def _check_confidence(value: float | None) -> None:
    if value is not None:
        _check_unit_interval(value)


@dataclass(frozen=True, slots=True, kw_only=True)
class InputIssue:
    code: str
    detail: str

    def __post_init__(self) -> None:
        if not self.code.strip() or not self.detail.strip():
            raise ValueError("an issue requires a code and detail")


@dataclass(frozen=True, slots=True, kw_only=True)
class TimePoint:
    clock_id: str
    ns: int

    def __post_init__(self) -> None:
        if not self.clock_id.strip() or type(self.ns) is not int or self.ns < 0:
            raise ValueError(
                "time requires a clock ID and nonnegative integer nanoseconds"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class SampleTime:
    source_at: TimePoint
    received_at: TimePoint
    aligned_at: TimePoint | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ProducerRef:
    producer_id: str
    origin: DataOrigin
    version: str | None = None
    configuration_id: str | None = None
    calibration_id: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class RecordMeta:
    session_id: str
    record_id: str
    producer: ProducerRef
    published_at: TimePoint
    schema_version: Literal["0.1-draft"] = "0.1-draft"


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageFrameRef:
    frame_id: str
    camera_id: str
    stream_name: str
    width_px: int
    height_px: int
    time: SampleTime

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value <= 0
            for value in (self.width_px, self.height_px)
        ):
            raise ValueError("frame dimensions must be positive integers")


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageFrameDTO:
    meta: RecordMeta
    frame: ImageFrameRef
    image_ref: str
    pixel_format: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Vector3:
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.x, self.y, self.z)):
            raise ValueError("vector components must be finite")


@dataclass(frozen=True, slots=True, kw_only=True)
class ImuSample:
    time: SampleTime
    value: Vector3


@dataclass(frozen=True, slots=True, kw_only=True)
class ImuBatchDTO:
    meta: RecordMeta
    imu_id: str
    coordinate_frame_id: str
    acceleration_kind: AccelerationKind
    acceleration_samples: tuple[ImuSample, ...]
    gyroscope_samples: tuple[ImuSample, ...]
    issues: tuple[InputIssue, ...] = ()

    def __post_init__(self) -> None:
        for samples in (self.acceleration_samples, self.gyroscope_samples):
            for previous, current in zip(samples, samples[1:]):
                a, b = previous.time.source_at, current.time.source_at
                if a.clock_id != b.clock_id or a.ns > b.ns:
                    raise ValueError(
                        "each IMU stream must be ordered within one source clock"
                    )


@dataclass(frozen=True, slots=True, kw_only=True)
class NormalizedPoint:
    x: float
    y: float

    def __post_init__(self) -> None:
        _check_unit_interval(self.x, self.y)


@dataclass(frozen=True, slots=True, kw_only=True)
class NormalizedBoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        _check_unit_interval(self.x_min, self.y_min, self.x_max, self.y_max)
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("box must have positive width and height")


@dataclass(frozen=True, slots=True, kw_only=True)
class TrafficLightAspect:
    shape: SignalShape
    color: SignalColor
    confidence: float | None = None

    def __post_init__(self) -> None:
        _check_confidence(self.confidence)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrafficLightDetection:
    detection_id: str
    bbox: NormalizedBoundingBox
    confidence: float | None
    aspects: tuple[TrafficLightAspect, ...]
    track_id: str | None = None

    def __post_init__(self) -> None:
        _check_confidence(self.confidence)


@dataclass(frozen=True, slots=True, kw_only=True)
class StopLineDetection:
    detection_id: str
    confidence: float | None
    bbox: NormalizedBoundingBox | None
    polyline: tuple[NormalizedPoint, ...] | None = None
    track_id: str | None = None

    def __post_init__(self) -> None:
        _check_confidence(self.confidence)
        if self.bbox is None and self.polyline is None:
            raise ValueError("a stop line requires a box or polyline")
        if self.polyline is not None and len(self.polyline) < 2:
            raise ValueError("a polyline requires at least two points")


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelResultMeta:
    record: RecordMeta
    frame: ImageFrameRef
    source_record_ids: tuple[str, ...]
    status: ResultStatus
    issues: tuple[InputIssue, ...] = ()

    def __post_init__(self) -> None:
        if self.status != ResultStatus.OK and not self.issues:
            raise ValueError("an unavailable or failed result requires a reason")


def _check_result(meta: ModelResultMeta, detection_ids: tuple[str, ...]) -> None:
    if meta.status != ResultStatus.OK and detection_ids:
        raise ValueError("an unavailable or failed result cannot contain detections")
    if len(set(detection_ids)) != len(detection_ids) or any(
        not key for key in detection_ids
    ):
        raise ValueError("detection IDs must be nonempty and unique within a result")


@dataclass(frozen=True, slots=True, kw_only=True)
class TrafficLightResultDTO:
    meta: ModelResultMeta
    detections: tuple[TrafficLightDetection, ...]

    def __post_init__(self) -> None:
        _check_result(self.meta, tuple(item.detection_id for item in self.detections))


@dataclass(frozen=True, slots=True, kw_only=True)
class StopLineResultDTO:
    meta: ModelResultMeta
    detections: tuple[StopLineDetection, ...]

    def __post_init__(self) -> None:
        _check_result(self.meta, tuple(item.detection_id for item in self.detections))


@dataclass(frozen=True, slots=True, kw_only=True)
class DetectionRef:
    result_record_id: str
    detection_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class DrivingContextDTO:
    meta: RecordMeta
    reference_at: TimePoint
    approach_id: str | None
    movement: Movement
    traffic_light: DetectionRef | None
    stop_line: DetectionRef | None
    issues: tuple[InputIssue, ...] = ()

    def __post_init__(self) -> None:
        unknown = self.movement == Movement.UNKNOWN or any(
            value is None
            for value in (self.approach_id, self.traffic_light, self.stop_line)
        )
        if unknown and not self.issues:
            raise ValueError(
                "an unknown direction, approach or target requires a reason"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class ScalarEstimate:
    value: float | None
    confidence: float | None = None
    issues: tuple[InputIssue, ...] = ()

    def __post_init__(self) -> None:
        _check_confidence(self.confidence)
        if self.value is None:
            if not self.issues:
                raise ValueError("a missing estimate requires a reason")
            if self.confidence is not None:
                raise ValueError("a missing estimate cannot have a confidence")
        elif not isfinite(self.value):
            raise ValueError("an estimate must be finite")


@dataclass(frozen=True, slots=True, kw_only=True)
class MotionEstimateDTO:
    meta: RecordMeta
    reference_at: TimePoint
    source_record_ids: tuple[str, ...]
    stop_line: DetectionRef | None
    speed_mps: ScalarEstimate
    forward_acceleration_mps2: ScalarEstimate
    distance_to_stop_line_m: ScalarEstimate
    arrival_time_s: ScalarEstimate

    def __post_init__(self) -> None:
        for estimate in (
            self.speed_mps,
            self.distance_to_stop_line_m,
            self.arrival_time_s,
        ):
            if estimate.value is not None and estimate.value < 0:
                raise ValueError("speed, distance and arrival time must be nonnegative")
        if self.stop_line is None and (
            self.distance_to_stop_line_m.value is not None
            or self.arrival_time_s.value is not None
        ):
            raise ValueError("distance and arrival time require a stop-line reference")
