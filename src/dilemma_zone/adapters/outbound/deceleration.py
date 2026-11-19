"""설정에서 정한 고정 감속도 정책을 제공한다."""

from dilemma_zone.application.ports.common.dto import DrivingContext
from dilemma_zone.application.ports.deceleration_policy.dto import DecelerationPolicy


class FixedDecelerationPolicyAdapter:
    """모든 주행 맥락에 같은 감속도 정책을 반환한다."""

    def __init__(self, policy: DecelerationPolicy) -> None:
        self._policy = policy

    def read_policy(self, context: DrivingContext) -> DecelerationPolicy:
        return self._policy
