"""속도 공급원이 연결되기 전 사용할 속도 입력 어댑터."""

from dilemma_zone.application.ports.common.dto import Observation


class UnavailableSpeed:
    def read_speed(self) -> Observation[float] | None:
        return None
