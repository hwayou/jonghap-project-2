"""평지와 일정 감속을 가정하는 정지·통과 조건 계산 어댑터."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.common.dto import Issue
from dilemma_zone.application.ports.dilemma_zone_conditions.dto import (
    DilemmaZoneInput,
    DilemmaZoneResult,
)


class KinematicConditions:
    def calculate(self, request: DilemmaZoneInput) -> DilemmaZoneResult:
        parameters = request.parameters
        speed = request.speed_mps
        stopping_distance = speed * parameters.reaction_time_s + speed**2 / (
            2 * request.deceleration_policy.deceleration_mps2
        )
        arrival = request.arrival_time_s
        return DilemmaZoneResult(
            session_id=request.session_id,
            observation_version=request.observation_version,
            context=request.context,
            yellow_event_id=request.yellow_event_id,
            can_stop=(stopping_distance + parameters.distance_margin_m <= request.distance_m)
            if arrival is not None
            else None,
            can_pass=(arrival + parameters.time_margin_s < request.yellow_remaining_s)
            if arrival is not None
            else None,
            issues=(Issue(code="missing_input", detail="arrival_time"),)
            if arrival is None
            else (),
            algorithm_version="stop-line-kinematic-dev-v1",
            configuration_version=parameters.version,
            deceleration_policy_version=request.deceleration_policy.version,
        )


def build(context: AdapterContext) -> KinematicConditions:
    return KinematicConditions()
