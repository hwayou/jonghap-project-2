"""차량 속도 센서를 선택하는 구성의 입력 어댑터 구현용 골격."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.common.dto import Observation
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort


class VehicleSpeedSensor(ReadSpeedObservationPort):
    def __init__(self, context: AdapterContext) -> None:
        # TODO: 선택한 속도계를 연결하고 세션 종료 시 해제하도록 context.resources에 등록한다.
        raise NotImplementedError("차량 속도 센서 초기화")

    def read_speed(self) -> Observation[float] | None:
        # TODO: 새 측정값을 0 이상 유한한 속력(m/s)으로 변환하고 실제 측정 시각과 출처를 담는다.
        # 새 표본이 없으면 None, 새 표본이 무효하면 value=None과 issues를 담은 관측을 반환한다.
        # 정차는 0.0이며, 센서 I/O 실패는 예외로 알린다.
        raise NotImplementedError("차량 속도 센서 표본 읽기")


def build(context: AdapterContext) -> VehicleSpeedSensor:
    return VehicleSpeedSensor(context)
