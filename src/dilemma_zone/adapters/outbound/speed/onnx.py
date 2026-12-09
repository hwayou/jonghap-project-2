"""속도 모델이 지정되면 ONNX 추정을, 생략되면 센서 입력을 선택한다."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.common.dto import Observation
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort

from ..common.onnx_bundle import OnnxBackend
from ._window import WindowSpeedReader


class UnavailableSpeed:
    def read_speed(self) -> Observation[float] | None:
        return None


def build(
    context: AdapterContext, *, backend: OnnxBackend = "cpu"
) -> ReadSpeedObservationPort:
    if context.model_id is None:
        return UnavailableSpeed()
    from ._flexinet import FlexiNetSpeed

    return WindowSpeedReader(FlexiNetSpeed(context, backend=backend), context)
