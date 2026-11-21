"""영상 속도 추정에 사용할 촬영 구간."""

from dataclasses import dataclass

from dilemma_zone.application.ports.camera.dto import CameraFrame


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
