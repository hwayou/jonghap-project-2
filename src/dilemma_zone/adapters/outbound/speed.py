"""모델 설정에 맞춰 기본 속도 입력원을 생성한다."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.common.dto import Observation
from dilemma_zone.application.ports.speed.port import (
    EstimateSpeedPort,
    ReadSpeedObservationPort,
)


class UnavailableSpeed:
    def read_speed(self) -> Observation[float] | None:
        return None


def build_speed(
    context: AdapterContext,
) -> ReadSpeedObservationPort | EstimateSpeedPort:
    if context.model_id is None:
        return UnavailableSpeed()
    from .flexinet_speed import FlexiNetSpeed

    return FlexiNetSpeed(context)
