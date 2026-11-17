"""앱의 불변 주행상태와 딜레마존 결정, 현재 판정의 유효성 확인."""

from dataclasses import dataclass, field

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
    observations: PerceptionObservations = field(default_factory=PerceptionObservations)
    results: tuple[ModelResult, ...] = ()
    input_sequence: int = 0
    version: int = 0
    updated_at: TimePoint | None = None
    issues: tuple[Issue, ...] = ()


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
