"""앱이 소유하는 관측·판정·전달 계약과 불변 주행상태 스냅샷."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Literal

from dilemma_zone.domain.values import (
    Judgement,
    NotificationIntent,
    classify_conditions,
)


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
class Vector3:
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.y, self.z)):
            raise ValueError("vector components must be finite")


@dataclass(frozen=True, slots=True, kw_only=True)
class RgbImage:
    """RGB 영상 데이터. 인코딩과 원본 영상 크기는 카메라 어댑터가 명시한다."""

    data: bytes
    encoding: str
    width: int
    height: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.data, bytes)
            or not self.data
            or not self.encoding.strip()
        ):
            raise ValueError("an RGB image requires immutable bytes and an encoding")
        if any(type(v) is not int or v <= 0 for v in (self.width, self.height)):
            raise ValueError("image dimensions must be positive integers")
        if self.encoding == "rgb8" and len(self.data) != self.width * self.height * 3:
            raise ValueError("rgb8 requires packed three-channel pixels")


@dataclass(frozen=True, slots=True, kw_only=True)
class DepthImage:
    """RGB 픽셀에 정렬한 깊이 영상. 행 우선 uint16 little-endian 형식이다.

    원시값에 scale_m을 곱하면 카메라 광축 방향의 깊이(m)가 된다.
    원시값 0은 측정 불가를 뜻하며, 정지선까지의 거리 0으로 해석하지 않는다.

    Attributes:

        [데이터 보관]
        data:    패딩 없는 깊이 영상 바이트
        width:   RGB 영상과 대응하는 가로 픽셀 수
        height:  RGB 영상과 대응하는 세로 픽셀 수

        [깊이 해석]
        scale_m: 원시 깊이값 한 단위의 미터 환산값
    """

    data: bytes
    width: int
    height: int
    scale_m: float

    def __post_init__(self) -> None:
        if any(type(v) is not int or v <= 0 for v in (self.width, self.height)):
            raise ValueError("depth dimensions must be positive integers")
        if (
            not isinstance(self.data, bytes)
            or len(self.data) != self.width * self.height * 2
        ):
            raise ValueError("depth requires packed immutable uint16 pixels")
        if (
            isinstance(self.scale_m, bool)
            or not isfinite(self.scale_m)
            or self.scale_m <= 0
        ):
            raise ValueError("depth scale must be finite and positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraFrame:
    """같은 촬영 묶음의 RGB 영상과 RGB 좌표에 정렬한 depth 영상이다.

    카메라 어댑터가 시각 대응과 공간 정렬을 완료한 뒤 생성한다.
    meta는 촬영 묶음의 공통 시각·식별정보이며 calibration_id로 보정정보를 참조한다.
    버퍼는 RGB와 depth를 한 단위로 보관·전달·해제한다.

    Attributes:

        [촬영 정보]
        meta:  촬영 시각·프레임 ID·보정정보 참조

        [영상 데이터]
        rgb:   정지선·신호등 인식에 사용할 RGB 영상
        depth: RGB 영상의 픽셀과 대응하는 깊이 영상
    """

    meta: ObservationMeta
    rgb: RgbImage
    depth: DepthImage

    def __post_init__(self) -> None:
        if not isinstance(self.rgb, RgbImage) or not isinstance(self.depth, DepthImage):
            raise ValueError("a camera frame requires RGB and depth images")
        if (self.rgb.width, self.rgb.height) != (self.depth.width, self.depth.height):
            raise ValueError("depth must be aligned to the RGB image dimensions")
        if self.meta.calibration_id is None or not self.meta.calibration_id.strip():
            raise ValueError("a camera frame requires a calibration reference")


@dataclass(frozen=True, slots=True, kw_only=True)
class ImuSample:
    meta: ObservationMeta
    acceleration_mps2: Vector3
    angular_velocity_rad_s: Vector3


@dataclass(frozen=True, slots=True, kw_only=True)
class SensorInputs:
    frames: tuple[CameraFrame, ...] = ()
    imu_samples: tuple[ImuSample, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelInput:
    sequence: int
    frame: CameraFrame
    imu_samples: tuple[ImuSample, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class PerceptionObservations:
    """Provisional projection into the existing decision contract, not raw detections."""

    direction: Observation[DrivingContext] | None = None
    signal: Observation[SignalState] | None = None
    timing: Observation[SignalTiming] | None = None
    motion: MotionObservations = field(default_factory=MotionObservations)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelResult:
    model_id: str
    model_version: str
    input_sequence: int
    frame_id: str
    input_at: TimePoint
    observations: PerceptionObservations
    issues: tuple[Issue, ...] = ()

    def __post_init__(self) -> None:
        if not all(
            (self.model_id.strip(), self.model_version.strip(), self.frame_id.strip())
        ):
            raise ValueError("model result requires model, version and frame IDs")
        if type(self.input_sequence) is not int or self.input_sequence <= 0:
            raise ValueError("model result requires a positive input sequence")


@dataclass(frozen=True, slots=True, kw_only=True)
class HardwareState:
    speed: Observation[float] | None = None
    latest_imu: ImuSample | None = None
    version: int = 0
    updated_at: TimePoint | None = None
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class PerceptionState:
    observations: PerceptionObservations = field(default_factory=PerceptionObservations)
    results: tuple[ModelResult, ...] = ()
    input_sequence: int = 0
    version: int = 0
    updated_at: TimePoint | None = None
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class DecelerationPolicy:
    """제동 계산의 양수 감속도 가정과 근거. 현재 IMU 가속도 관측과 구분한다.

    applicability는 제공자가 명시한 적용 조건이며 노면 상태의 측정 결과가 아니다.
    값·출처·적용 조건을 변경한 제공자는 새 정책 버전을 사용해야 한다.
    """

    version: str
    source: str
    applicability: str
    deceleration_mps2: float

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.version, self.source, self.applicability)
        ):
            raise ValueError(
                "deceleration policy requires version, source and applicability"
            )
        value = self.deceleration_mps2
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError("deceleration must be finite and positive in m/s²")


@dataclass(frozen=True, slots=True, kw_only=True)
class DilemmaParameters:
    version: str
    source: str
    reaction_time_s: float
    time_margin_s: float
    distance_margin_m: float

    def __post_init__(self) -> None:
        if not self.version.strip() or not self.source.strip():
            raise ValueError("parameters require version and source")
        values = (
            self.reaction_time_s,
            self.time_margin_s,
            self.distance_margin_m,
        )
        if any(not isfinite(v) or v < 0 for v in values):
            raise ValueError("parameters must be finite and nonnegative")


@dataclass(frozen=True, slots=True, kw_only=True)
class ValidationPolicy:
    """#63에서 정할 값은 호출 측이 주입한다. 내장 실차 기준값은 없다."""

    max_age_ns: int
    max_skew_ns: int
    recovery_window_ns: int
    require_arrival_time: bool
    require_acceleration: bool

    def __post_init__(self) -> None:
        if any(
            type(v) is not int or v < 0
            for v in (self.max_age_ns, self.max_skew_ns, self.recovery_window_ns)
        ):
            raise ValueError("validation intervals must be nonnegative integer ns")


@dataclass(frozen=True, slots=True, kw_only=True)
class DeliveryPolicy:
    """None은 같은 신호 사건·알림 상태의 성공한 전달을 반복하지 않는 시험 설정."""

    repeat_interval_ns: int | None

    def __post_init__(self) -> None:
        v = self.repeat_interval_ns
        if v is not None and (type(v) is not int or v <= 0):
            raise ValueError("repeat interval must be positive integer ns or None")


@dataclass(frozen=True, slots=True, kw_only=True)
class DilemmaZoneInput:
    """수치 필드는 검증한 판정 입력이며 observations는 원천 관측·출처의 근거다."""

    session_id: str
    observation_version: int
    context: DrivingContext
    yellow_event_id: str
    decided_at: TimePoint
    speed_mps: float
    distance_m: float
    arrival_time_s: float | None
    acceleration_mps2: float | None
    yellow_remaining_s: float
    parameters: DilemmaParameters
    deceleration_policy: DecelerationPolicy
    observations: DrivingObservations
    model_results: tuple[ModelResult, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class DilemmaZoneResult:
    session_id: str
    observation_version: int
    context: DrivingContext
    yellow_event_id: str
    can_stop: bool | None
    can_pass: bool | None
    algorithm_version: str
    configuration_version: str
    deceleration_policy_version: str
    issues: tuple[Issue, ...] = ()

    def __post_init__(self) -> None:
        judgement = classify_conditions(self.can_stop, self.can_pass)
        if judgement == Judgement.UNDETERMINED and not self.issues:
            raise ValueError("an undetermined result requires a reason")
        if not all(
            v.strip()
            for v in (
                self.algorithm_version,
                self.configuration_version,
                self.deceleration_policy_version,
            )
        ):
            raise ValueError(
                "result requires algorithm, configuration and policy versions"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class DilemmaZoneDecision:
    """정지·통과 조건과 알림·복구 정책을 종합한 딜레마존 결정이다.

    Attributes:

        [판정 대상]
        observation_version: 판정에 사용한 관측 버전
        context:             진행 방향 및 판정 대상 정보
        yellow_event_id:     판정 대상 황색 신호 사건 ID

        [판정 결과]
        judgement:           정지·통과 가능 조합 및 판단불가·범위 밖 분류
        notification:        판정 결과에 따른 요구 알림 상태

        [유효기간]
        decided_at:          결정 시각
        valid_until:         판정 유효기간의 종료 시각

        [판정 근거]
        issues:              입력·계산·복구 규칙의 실패 사유
        request:             외부 판정 알고리즘에 전달한 입력
        result:              외부 판정 알고리즘의 반환 결과
    """

    observation_version: int
    context: DrivingContext | None
    yellow_event_id: str | None
    decided_at: TimePoint
    valid_until: TimePoint
    judgement: Judgement
    notification: NotificationIntent
    issues: tuple[Issue, ...]
    request: DilemmaZoneInput | None = None
    result: DilemmaZoneResult | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class DeliveryReceipt:
    delivery_key: str
    semantic_key: str
    state_version: int
    decision_version: int
    processed_at: TimePoint
    success: bool
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class DrivingState:
    """관측·판정·전달 결과를 담은 불변 주행상태 스냅샷이다.

    Attributes:

        [식별·버전]
        session_id:            주행 세션 ID
        version:               전체 상태 버전
        observation_version:   판정에 사용하는 관측 버전
        decision_version:      판정 결과 반영 버전

        [관측·판정]
        hardware:              속도·최신 IMU 및 수집 상태
        perception:            모델 관측 및 추론 처리 상태
        decision:              마지막으로 반영한 딜레마존 결정

        [처리 기록]
        notification_delivery: 마지막 알림 전달 결과
        output_delivery:       마지막 상태 출력 결과
        recording_issue:       최근 기록 처리의 실패 사유
    """

    session_id: str
    version: int = 0
    observation_version: int = 0
    decision_version: int = 0
    hardware: HardwareState = field(default_factory=HardwareState)
    perception: PerceptionState = field(default_factory=PerceptionState)
    decision: DilemmaZoneDecision | None = None
    notification_delivery: DeliveryReceipt | None = None
    output_delivery: DeliveryReceipt | None = None
    recording_issue: Issue | None = None

    @property
    def observations(self) -> DrivingObservations:
        p = self.perception.observations
        return DrivingObservations(
            speed=self.hardware.speed,
            direction=p.direction,
            signal=p.signal,
            timing=p.timing,
            motion=p.motion,
        )

    def current_decision(self, now: TimePoint) -> DilemmaZoneDecision | None:
        decision = self.decision
        if (
            decision is not None
            and decision.observation_version == self.observation_version
            and (
                decision.decided_at.clock_id
                == now.clock_id
                == decision.valid_until.clock_id
            )
            and decision.decided_at.ns <= now.ns <= decision.valid_until.ns
        ):
            return decision
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class NotificationRequest:
    delivery_key: str
    semantic_key: str
    requested_at: TimePoint
    state_version: int
    decision_version: int
    context: DrivingContext | None
    judgement: Judgement
    intent: NotificationIntent
    issues: tuple[Issue, ...]
    decision: DilemmaZoneDecision | None


@dataclass(frozen=True, slots=True, kw_only=True)
class OutputRequest:
    requested_at: TimePoint
    snapshot: DrivingState
    current_decision: DilemmaZoneDecision | None


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceRecord:
    operation: Literal["collect", "infer", "decide", "notify", "output"]
    recorded_at: TimePoint
    snapshot: DrivingState
    issues: tuple[Issue, ...] = ()
    decision: DilemmaZoneDecision | None = None
