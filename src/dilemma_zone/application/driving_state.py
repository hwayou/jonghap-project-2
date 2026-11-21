"""관측·판정·전달 결과를 담는 주행상태."""

from dataclasses import dataclass, field

from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import (
    DeliveryReceipt,
    DrivingContext,
    DrivingObservations,
    Issue,
    Observation,
    TimePoint,
)
from dilemma_zone.application.ports.dilemma_zone_conditions.dto import (
    DilemmaZoneInput,
    DilemmaZoneResult,
)
from dilemma_zone.application.ports.imu.dto import ImuSample
from dilemma_zone.application.ports.model_inference.dto import (
    ModelResult,
    PerceptionObservations,
)
from dilemma_zone.domain.values import Judgement, NotificationIntent


@dataclass(frozen=True, slots=True, kw_only=True)
class HardwareState:
    speed: Observation[float] | None = None
    latest_imu: ImuSample | None = None
    version: int = 0
    updated_at: TimePoint | None = None
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class PerceptionState:
    estimated_speed: Observation[float] | None = None
    observations: PerceptionObservations = field(default_factory=PerceptionObservations)
    results: tuple[ModelResult, ...] = ()
    input_sequence: int = 0
    version: int = 0
    updated_at: TimePoint | None = None
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class DilemmaZoneDecision:
    """특정 관측 버전과 황색 신호 사건에 대한 판정, 요구 알림, 판정 근거를 담는다."""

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
class DrivingState:
    """한 세션의 관측·판정·전달 결과를 담은 불변 스냅샷이다.

    decision은 마지막으로 저장한 판정이다. 지금도 유효한지는 current_decision()으로 확인한다.
    """

    session_id: str
    latest_frame: CameraFrame | None = field(default=None, repr=False, compare=False)
    frame_sequence: int = 0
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
    def frame_results(self) -> tuple[ModelResult, ...]:
        """현재 영상에 겹쳐 그릴 수 있는 모델 결과를 반환한다."""
        frame = self.latest_frame
        if frame is None:
            return ()
        return tuple(
            result
            for result in self.perception.results
            if result.frame_id == frame.meta.record_id
        )

    @property
    def observations(self) -> DrivingObservations:
        p = self.perception.observations
        return DrivingObservations(
            speed=self.perception.estimated_speed or self.hardware.speed,
            direction=p.direction,
            signal=p.signal,
            timing=p.timing,
            motion=p.motion,
        )

    def current_decision(self, now: TimePoint) -> DilemmaZoneDecision | None:
        """관측 버전과 시계가 일치하고 now가 판정 시각부터 만료 시각 사이면 판정을 반환한다.

        시작과 끝 시각을 모두 포함한다. 판정이 없거나 조건을 벗어나면 None을 반환한다.
        """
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
