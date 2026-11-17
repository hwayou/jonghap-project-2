"""자차 속도 관측 조회 포트."""

from typing import Protocol

from dilemma_zone.application.ports.common.dto import Observation


class ReadSpeedObservationPort(Protocol):
    """자차 속도를 취득·추정 방식과 독립적으로 조회한다.

    UC-01A가 호출하고 GPS 등 속도 제공 어댑터가 구현한다.
    속력은 m/s 단위의 0 이상 유한값이며, 원천 시각·출처·품질을 함께 반환한다.
    실제 정차인 0과 취득 불가인 Observation(value=None, issues=...)를 구분한다.
    """

    def read_speed(self) -> Observation[float] | None: ...
