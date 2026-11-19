"""IMU 표본 입력 데이터."""

from dataclasses import dataclass
from math import isfinite

from dilemma_zone.application.ports.common.dto import ObservationMeta


@dataclass(frozen=True, slots=True, kw_only=True)
class Vector3:
    """IMU 측정값을 세 축의 성분으로 나타낸다. 각 성분은 유한한 값이어야 한다."""

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.y, self.z)):
            raise ValueError("vector components must be finite")


@dataclass(frozen=True, slots=True, kw_only=True)
class ImuSample:
    """한 시점에 측정한 3축 가속도(m/s²)와 3축 각속도(rad/s)를 묶는다.

    두 측정값은 meta의 관측 시각을 공유한다. 버퍼는 이 시각을 기준으로
    카메라 프레임과 함께 모델에 전달할 표본을 고른다.
    """

    meta: ObservationMeta
    acceleration_mps2: Vector3
    angular_velocity_rad_s: Vector3
