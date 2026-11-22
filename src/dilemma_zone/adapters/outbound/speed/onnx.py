"""속도 모델이 지정되면 ONNX 추정을, 생략되면 센서 입력을 선택한다."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.common.dto import Observation
from dilemma_zone.application.ports.speed.port import (
    EstimateSpeedPort,
    ReadSpeedObservationPort,
)

from ..common.onnx_bundle import OnnxBackend


class UnavailableSpeed:
    def read_speed(self) -> Observation[float] | None:
        return None


def build(
    context: AdapterContext, *, backend: OnnxBackend = "cpu"
) -> ReadSpeedObservationPort | EstimateSpeedPort:
    if context.model_id is None:
        return UnavailableSpeed()
    from ._flexinet import FlexiNetSpeed

    return FlexiNetSpeed(context, backend=backend)
