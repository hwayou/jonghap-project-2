"""공유 입력을 이용한 모델 추론 데이터."""

from dataclasses import dataclass, field

from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import (
    DrivingContext,
    Issue,
    MotionObservations,
    Observation,
    SignalState,
    SignalTiming,
    TimePoint,
)
from dilemma_zone.application.ports.imu.dto import ImuSample


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelInput:
    sequence: int
    frame: CameraFrame
    imu_samples: tuple[ImuSample, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class PerceptionObservations:
    """Provisional projection into the existing decision contract, not raw detections."""

    direction: Observation[DrivingContext] | None = None
    signal: Observation[SignalState] | None = None
    timing: Observation[SignalTiming] | None = None
    motion: MotionObservations = field(default_factory=MotionObservations)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelResult:
    model_id: str
    model_version: str
    input_sequence: int
    frame_id: str
    input_at: TimePoint
    observations: PerceptionObservations
    issues: tuple[Issue, ...] = ()

    def __post_init__(self) -> None:
        if not all(
            (self.model_id.strip(), self.model_version.strip(), self.frame_id.strip())
        ):
            raise ValueError("model result requires model, version and frame IDs")
        if type(self.input_sequence) is not int or self.input_sequence <= 0:
            raise ValueError("model result requires a positive input sequence")
