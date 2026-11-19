"""제동 계산에 적용할 감속도 정책 조회 포트."""

from typing import Protocol

from dilemma_zone.application.ports.common.dto import DrivingContext
from dilemma_zone.application.ports.deceleration_policy.dto import DecelerationPolicy


class ReadDecelerationPolicyPort(Protocol):
    """주어진 주행 맥락에서 제동 계산에 쓸 감속도 정책을 반환한다.

    감속도(m/s²)는 양수이며 정책에 출처·적용 조건·버전을 함께 담는다.
    정책을 조회할 수 없거나 해당 맥락에 적용할 수 없으면 예외를 일으킨다.
    이때 판정 서비스는 정지·통과 조건 계산을 건너뛴다.
    """

    def read_policy(self, context: DrivingContext) -> DecelerationPolicy: ...
