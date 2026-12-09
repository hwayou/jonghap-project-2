"""영상 속도 추정에 사용할 촬영 구간."""

from dataclasses import dataclass, replace

from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import Observation, ObservationMeta


@dataclass(frozen=True, slots=True, kw_only=True)
class CenterFrameSpeed(Observation[float]):
    """중심 프레임의 속력과 모델이 요구하는 후속 영상의 길이. 기준 시각은 meta에 보존한다."""

    lookahead_ns: int

    def __post_init__(self) -> None:
        Observation.__post_init__(self)
        if type(self.lookahead_ns) is not int or self.lookahead_ns < 0:
            raise ValueError("speed lookahead must be nonnegative integer nanoseconds")
        object.__setattr__(self, "meta", replace(self.meta, lookahead_ns=self.lookahead_ns))


@dataclass(frozen=True, slots=True, kw_only=True)
class FilteredSpeed(Observation[float]):
    """현재 프레임의 추정 속도, 마지막 영상 기준점과 속도 분산 (m/s)²."""

    visual_anchor: ObservationMeta
    variance_m2_s2: float


@dataclass(frozen=True, slots=True, kw_only=True)
class SpeedWindowSpec:
    """기준 프레임 앞뒤로 필요한 표본 수와 촬영 시각 기준 표본 간격."""

    radius: int
    period_ns: int

    def __post_init__(self) -> None:
        if type(self.radius) is not int or self.radius < 0:
            raise ValueError("speed window radius must be a nonnegative integer")
        if type(self.period_ns) is not int or self.period_ns <= 0:
            raise ValueError("speed sample period must be a positive integer")


@dataclass(frozen=True, slots=True, kw_only=True)
class SpeedEstimationInput:
    frames: tuple[CameraFrame, ...]

    def __post_init__(self) -> None:
        if len(self.frames) % 2 != 1:
            raise ValueError("a speed window requires a unique center frame")

    @property
    def reference_frame(self) -> CameraFrame:
        return self.frames[len(self.frames) // 2]
