"""제동 계산에 적용할 감속도 정책 조회 포트."""

from typing import Protocol

from dilemma_zone.application.ports.common.dto import DrivingContext
from dilemma_zone.application.ports.deceleration_policy.dto import DecelerationPolicy


class ReadDecelerationPolicyPort(Protocol):
    """UC-02가 검증한 주행 맥락에 적용할 제동 감속도 정책을 조회한다.

    센서의 현재 가속도가 아닌 계산에 사용할 양수 감속도(m/s²)를 반환한다.
    제공자는 출처·적용 조건·버전을 포함한 불변 정책을 반환하고, 조회 실패나
    적용할 수 없는 맥락은 예외로 알린다. UC-02는 실패 시 계산을 호출하지 않는다.
    """

    def read_policy(self, context: DrivingContext) -> DecelerationPolicy: ...
