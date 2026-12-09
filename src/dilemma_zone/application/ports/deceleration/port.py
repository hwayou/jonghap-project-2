"""제동 계산에 사용할 감속값 조회 포트."""

from typing import Protocol

from dilemma_zone.application.ports.common.dto import DrivingContext
from dilemma_zone.application.ports.deceleration.dto import DecelerationPolicy


class ReadDecelerationValuePort(Protocol):
    """주어진 주행 맥락에서 제동 계산에 쓸 감속값과 근거를 반환한다.

    감속도(m/s²)는 양수이며 반환값에 출처·적용 조건·버전을 함께 담는다.
    감속값을 조회할 수 없거나 해당 맥락에 적용할 수 없으면 예외를 일으킨다.
    이때 판정 서비스는 정지·통과 조건 계산을 건너뛴다.
    """

    def read_deceleration_value(self, context: DrivingContext) -> DecelerationPolicy: ...
