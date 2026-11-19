"""제동 계산에 적용할 감속도 정책 조회 데이터."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True, kw_only=True)
class DecelerationPolicy:
    """제동 계산에 가정한 감속도(m/s²)와 그 근거를 담는다.

    감속도는 유한한 양수이며 applicability는 제공자가 정한 적용 조건이다.
    감속도·출처·적용 조건 중 하나라도 바꾸면 새 버전을 부여한다.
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
