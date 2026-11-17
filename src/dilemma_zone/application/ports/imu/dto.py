"""IMU 표본 입력 데이터."""

from dataclasses import dataclass
from math import isfinite

from dilemma_zone.application.ports.common.dto import ObservationMeta


@dataclass(frozen=True, slots=True, kw_only=True)
class Vector3:
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.y, self.z)):
            raise ValueError("vector components must be finite")


@dataclass(frozen=True, slots=True, kw_only=True)
class ImuSample:
    meta: ObservationMeta
    acceleration_mps2: Vector3
    angular_velocity_rad_s: Vector3
