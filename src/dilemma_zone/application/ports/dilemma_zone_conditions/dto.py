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
