"""제동 계산에 적용할 감속도 정책 조회 데이터."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True, kw_only=True)
class DecelerationPolicy:
    """제동 계산의 양수 감속도 가정과 근거. 현재 IMU 가속도 관측과 구분한다.

    applicability는 제공자가 명시한 적용 조건이며 노면 상태의 측정 결과가 아니다.
    값·출처·적용 조건을 변경한 제공자는 새 정책 버전을 사용해야 한다.
    """

    version: str
    source: str
    applicability: str
    deceleration_mps2: float

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.version, self.source, self.applicability)
        ):
            raise ValueError(
                "deceleration policy requires version, source and applicability"
            )
        value = self.deceleration_mps2
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError("deceleration must be finite and positive in m/s²")
