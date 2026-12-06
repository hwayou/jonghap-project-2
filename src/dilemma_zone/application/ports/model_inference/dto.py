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
    """모든 모델에 공통으로 전달할 카메라 프레임 하나와 IMU 표본을 묶는다.

    sequence는 버퍼가 1부터 매기는 입력 순번이다. IMU를 사용하면 imu_samples에
    프레임 촬영 시각까지의 조회 구간에서 얻은 표본이 하나 이상 들어간다.
    IMU를 끄면 imu_samples는 빈 튜플이다. speed는 워커에 입력을 제출할 때의 속도
    관측이다. 도달시간 계산에는 기준 시각이 맞는 표본만 사용할 수 있다.
    """

    sequence: int
    frame: CameraFrame
    imu_samples: tuple[ImuSample, ...]
    speed: Observation[float] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class PerceptionObservations:
    """모델이 제공한 주행 맥락, 신호, 황색 지속 시간, 차량 움직임을 묶는다.

    각 모델은 자신이 제공하는 항목만 채운다. 같은 항목에 서로 다른 관측이
    들어오면 추론 서비스가 충돌 사유를 기록하고 해당 항목을 비운다.
    """

    direction: Observation[DrivingContext] | None = None
    signal: Observation[SignalState] | None = None
    timing: Observation[SignalTiming] | None = None
    motion: MotionObservations = field(default_factory=MotionObservations)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelResult:
    """어떤 모델이 어떤 프레임을 처리했는지 기록한다.

    input_sequence는 요청의 입력 순번, frame_id는 프레임의 record_id와 같아야
    한다. input_at에는 프레임의 aligned_at을 쓰고, 없으면 source_at을 쓴다.
    """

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


@dataclass(frozen=True, slots=True, kw_only=True)
class SignalDetection:
    """원본 영상 좌표계의 신호 검출 상자와 모델 점수."""

    label: str
    score: float
    box_xyxy: tuple[float, float, float, float]


LIGHT_ABSENCE_NS = 1_000_000_000


@dataclass(frozen=True, slots=True)
class LightTracks:
    """현재 검출된 트랙과 재검출을 기다리는 트랙까지 포함한 집합."""

    at: TimePoint
    visible: frozenset[int]
    active: frozenset[int]


@dataclass(frozen=True, slots=True, kw_only=True)
class TrafficResult(ModelResult):
    """판정용 관측과 영상 위에 표시할 신호 후보를 함께 전달한다."""

    detections: tuple[SignalDetection, ...]
    target_index: int | None = None
    light_tracks: LightTracks | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StopLineResult(ModelResult):
    """원본 크기의 uint8 마스크를 행 우선으로 전달한다.

    클래스는 배경 0, 정지선 1, 횡단보도 2이다.
    """

    mask: bytes = field(repr=False)
    width: int
    height: int

    def __post_init__(self) -> None:
        ModelResult.__post_init__(self)
        if any(
            type(value) is not int or value <= 0 for value in (self.width, self.height)
        ):
            raise ValueError("mask dimensions must be positive integers")
        if (
            not isinstance(self.mask, bytes)
            or len(self.mask) != self.width * self.height
        ):
            raise ValueError("stop-line mask requires one byte per pixel")
