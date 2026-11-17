"""주입한 고정 감속도 정책을 제공한다. 제동 성능의 실시간 추정기는 아니다."""

from dilemma_zone.application.ports.common.dto import DrivingContext
from dilemma_zone.application.ports.deceleration_policy.dto import DecelerationPolicy


class FixedDecelerationPolicyAdapter:
    """고정 정책의 값·버전·출처·적용 조건을 함께 반환한다."""

    def __init__(self, policy: DecelerationPolicy) -> None:
        self._policy = policy

    def read_policy(self, context: DrivingContext) -> DecelerationPolicy:
        return self._policy
