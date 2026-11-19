"""딜레마존의 정지·통과 조건 계산 데이터."""

from dataclasses import dataclass

from dilemma_zone.application.policies import DilemmaParameters
from dilemma_zone.application.ports.common.dto import (
    DrivingContext,
    DrivingObservations,
    Issue,
    TimePoint,
)
from dilemma_zone.application.ports.deceleration_policy.dto import DecelerationPolicy
from dilemma_zone.application.ports.model_inference.dto import ModelResult
from dilemma_zone.domain.values import Judgement, classify_conditions


@dataclass(frozen=True, slots=True, kw_only=True)
class DilemmaZoneInput:
    """한 황색 신호에서 정지·통과 가능 여부를 계산하는 데 필요한 입력을 담는다.

    distance_m와 arrival_time_s는 같은 정지선을 기준으로 한다. yellow_remaining_s는
    판정 시점에 황색 신호가 끝날 때까지 남은 시간이다. 도달 시간과 차량 가속도는
    검증 정책에서 선택 항목으로 정한 경우 None일 수 있다.

    observations와 model_results는 입력 수치의 근거다. parameters에는 반응 시간과
    여유 시간·거리를, deceleration_policy에는 제동 계산에 가정할 감속도를 담는다.
    """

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
    """한 판정 요청에 대한 정지·통과 가능 여부와 계산에 사용한 버전을 담는다.

    can_stop과 can_pass가 모두 False이면 두 조건 모두 충족하지 못했다는 뜻이다.
    판단할 수 없으면 둘 다 None으로 두고 issues에 사유를 하나 이상 적는다.

    세션, 관측 버전, 주행 맥락, 황색 신호 사건은 요청과 일치해야 한다.
    계산에 사용한 알고리즘 버전과 요청에 지정된 설정·감속도 정책 버전을 함께 남긴다.
    """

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
