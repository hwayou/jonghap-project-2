"""속도 어댑터가 사용하는 3축 가속도 표본 조회 계약."""

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from dilemma_zone.application.ports.common.dto import Observation


@dataclass(frozen=True, slots=True, kw_only=True)
class Vector3:
    """IMU 측정값을 세 축의 성분으로 나타낸다. 각 성분은 유한한 값이어야 한다."""

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.y, self.z)):
            raise ValueError("vector components must be finite")


class ReadAccelerationsPort(Protocol):
    """카메라와 세션·공급원 ID를 공유하는 내장 가속도 표본(m/s²)을 한 번씩 반환한다."""

    def read_accelerations(self) -> tuple[Observation[Vector3], ...]: ...
