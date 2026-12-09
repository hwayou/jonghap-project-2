"""여러 포트가 공유하는 시각·관측·주행 맥락·전달 결과 데이터."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Literal


@dataclass(frozen=True, slots=True, kw_only=True)
class Issue:
    """code로 문제의 종류를 구분하고, detail에 대상이나 구체적인 사유를 적는다."""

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
    """차량의 진행 방향. 방향을 확인할 수 없으면 UNKNOWN을 쓴다."""

    STRAIGHT = "straight"
    LEFT = "left"
    UNKNOWN = "unknown"


class SignalColor(StrEnum):
    """관측한 신호 색. 색을 확인할 수 없으면 UNKNOWN을 쓴다."""

    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True, kw_only=True)
class DrivingContext:
    """차량이 어느 진입로에서 어느 방향으로 가는지, 어떤 신호와 정지선이 적용되는지 나타낸다.

    진입로·신호·정지선 중 하나라도 식별하지 못하거나 진행 방향이 UNKNOWN이면
    정지·통과 가능 여부를 판단할 수 없다.
    """

    approach_id: str | None
    movement: Movement
    signal_id: str | None
    stop_line_id: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class SignalState:
    """특정 진입로와 진행 방향에 적용되는 신호의 현재 색을 담는다.

    황색 신호의 남은 시간을 계산하려면 yellow_event_id로 이번 황색 신호를
    식별하고, yellow_started_at에 확인된 황색 전환 시각을 담아야 한다.
    """

    approach_id: str
    signal_id: str
    movement: Movement
    color: SignalColor
    yellow_event_id: str | None = None
    yellow_started_at: TimePoint | None = None
    # 누락 프레임이 있는 전환에서 첫 황색 관측보다 일찍 시작했을 수 있는 시간 폭.
    yellow_start_uncertainty_ns: int = 0

    def __post_init__(self) -> None:
        if type(self.yellow_start_uncertainty_ns) is not int or self.yellow_start_uncertainty_ns < 0:
            raise ValueError("yellow start uncertainty must be nonnegative integer ns")


@dataclass(frozen=True, slots=True, kw_only=True)
class SignalTiming:
    """해당 신호와 진행 방향에서 황색 신호가 지속되는 전체 시간(초)을 담는다."""

    signal_id: str
    movement: Movement
    yellow_duration_s: float

    def __post_init__(self) -> None:
        if not isfinite(self.yellow_duration_s) or self.yellow_duration_s <= 0:
            raise ValueError("yellow duration must be finite and positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationMeta:
    """관측의 식별자와 출처, 측정 시각과 수신 시각을 담는다.

    source_at은 원래 측정 시각이고 received_at은 앱이 표본을 받은 시각이다.
    다른 시계에서 측정했으면 공통 시계로 환산한 측정 시각을 aligned_at에 담는다.
    record_id는 개별 표본을, target_id는 그 표본이 가리키는 신호나 정지선을
    식별한다. confidence가 있으면 0부터 1까지의 유한한 값이어야 한다.
    valid_until은 관측에 별도 만료 시각이 있을 때 공통 시계 기준으로 지정한다.
    """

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
    lookahead_ns: int = 0
    valid_until: TimePoint | None = None

    def __post_init__(self) -> None:
        if not all(
            (self.session_id.strip(), self.record_id.strip(), self.provider_id.strip())
        ):
            raise ValueError("observation requires session, record and provider IDs")
        if type(self.lookahead_ns) is not int or self.lookahead_ns < 0:
            raise ValueError("observation lookahead must be nonnegative integer nanoseconds")
        at = self.aligned_at or self.source_at
        if self.valid_until is not None and (
            self.valid_until.clock_id != at.clock_id or self.valid_until.ns < at.ns
        ):
            raise ValueError("valid_until must use the observation clock and follow the observation time")
        if self.confidence is not None and (
            not isfinite(self.confidence) or not 0 <= self.confidence <= 1
        ):
            raise ValueError("confidence must be finite and between 0 and 1")


@dataclass(frozen=True, slots=True, kw_only=True)
class Observation[T]:
    """관측값을 얻지 못하면 value를 None으로 두고 issues에 사유를 하나 이상 담는다."""

    value: T | None
    meta: ObservationMeta
    issues: tuple[Issue, ...] = ()

    def __post_init__(self) -> None:
        if self.value is None and not self.issues:
            raise ValueError("an unavailable observation requires a reason")


@dataclass(frozen=True, slots=True, kw_only=True)
class MotionObservations:
    """정지선까지의 거리(m)와 예상 도달 시간(초), 차량 가속도(m/s²)를 담는다.

    거리와 도달 시간의 target_id는 판정 대상 정지선을 가리켜야 한다.
    가속도는 음수일 수 있으며, 제동 계산에 가정한 감속도는 별도 정책에서 정한다.
    """

    distance: Observation[float] | None = None
    arrival_time: Observation[float] | None = None
    acceleration: Observation[float] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class DrivingObservations:
    """하드웨어에서 읽은 속도와 모델이 추론한 관측을 판정용으로 묶는다."""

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
    """알림 전달이나 상태 출력이 끝난 시각과 성공 여부를 기록한다.

    state_version과 decision_version은 요청 당시의 버전이다. delivery_key는
    한 번의 전달을 식별하며, 같은 알림을 재시도할 때는 이전 키를 쓴다.
    semantic_key는 알림에서는 같은 내용을, 출력에서는 같은 상태 버전을 식별한다.
    """

    delivery_key: str
    semantic_key: str
    state_version: int
    decision_version: int
    processed_at: TimePoint
    success: bool
    issues: tuple[Issue, ...] = ()
