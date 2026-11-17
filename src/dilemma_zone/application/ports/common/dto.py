"""여러 포트가 공유하는 시각·관측·주행 맥락·전달 결과 데이터."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Literal


@dataclass(frozen=True, slots=True, kw_only=True)
class Issue:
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
                "time requires a clock and nonnegative integer nanoseconds"
            )


class Movement(StrEnum):
    STRAIGHT = "straight"
    LEFT = "left"
    UNKNOWN = "unknown"


class SignalColor(StrEnum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True, kw_only=True)
class DrivingContext:
    approach_id: str | None
    movement: Movement
    signal_id: str | None
    stop_line_id: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class SignalState:
    approach_id: str
    signal_id: str
    movement: Movement
    color: SignalColor
    yellow_event_id: str | None = None
    yellow_started_at: TimePoint | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SignalTiming:
    signal_id: str
    movement: Movement
    yellow_duration_s: float

    def __post_init__(self) -> None:
        if not isfinite(self.yellow_duration_s) or self.yellow_duration_s <= 0:
            raise ValueError("yellow duration must be finite and positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationMeta:
    session_id: str
    record_id: str
    provider_id: str
    source_at: TimePoint
    received_at: TimePoint
    aligned_at: TimePoint | None
    origin: Literal["live", "replay", "synthetic"]
    target_id: str | None = None
    confidence: float | None = None
    configuration_id: str | None = None
    calibration_id: str | None = None

    def __post_init__(self) -> None:
        if not all(
            (self.session_id.strip(), self.record_id.strip(), self.provider_id.strip())
        ):
            raise ValueError("observation requires session, record and provider IDs")
        if self.confidence is not None and (
            not isfinite(self.confidence) or not 0 <= self.confidence <= 1
        ):
            raise ValueError("confidence must be finite and between 0 and 1")


@dataclass(frozen=True, slots=True, kw_only=True)
class Observation[T]:
    value: T | None
    meta: ObservationMeta
    issues: tuple[Issue, ...] = ()

    def __post_init__(self) -> None:
        if self.value is None and not self.issues:
            raise ValueError("an unavailable observation requires a reason")


@dataclass(frozen=True, slots=True, kw_only=True)
class MotionObservations:
    distance: Observation[float] | None = None
    arrival_time: Observation[float] | None = None
    acceleration: Observation[float] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class DrivingObservations:
    """Read-only projection of hardware and perception for UC-02."""

    direction: Observation[DrivingContext] | None = None
    speed: Observation[float] | None = None
    signal: Observation[SignalState] | None = None
    timing: Observation[SignalTiming] | None = None
    motion: MotionObservations = field(default_factory=MotionObservations)

    @property
    def context(self) -> DrivingContext | None:
        return self.direction.value if self.direction is not None else None


@dataclass(frozen=True, slots=True, kw_only=True)
class DeliveryReceipt:
    delivery_key: str
    semantic_key: str
    state_version: int
    decision_version: int
    processed_at: TimePoint
    success: bool
    issues: tuple[Issue, ...] = ()
