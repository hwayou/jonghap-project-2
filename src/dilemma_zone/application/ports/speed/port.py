"""자차 속도 관측 조회 포트."""

from typing import Protocol, runtime_checkable

from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import Observation
from dilemma_zone.application.ports.speed.dto import (
    SpeedEstimationInput,
    SpeedWindowSpec,
)


@runtime_checkable
class ReadSpeedObservationPort(Protocol):
    """차량의 속력(m/s)과 측정 시각·출처·품질을 반환한다.

    속력은 0 이상의 유한한 값이며 0은 정차를 뜻한다. 새 표본이 없으면 None을
    반환해 이전 관측을 유지한다. 새 표본에서 속력을 얻지 못했으면 관측값을
    None으로 두고 issues에 사유를 담는다.

    측정 시각과 수신 시각을 함께 제공한다. 조회 예외가 발생하면 수집기는
    속도 관측을 비우고 실패 사유를 기록한다.
    """

    def read_speed(self) -> Observation[float] | None: ...


@runtime_checkable
class EstimateSpeedPort(Protocol):
    """촬영 구간을 받아 가운데 프레임 시각의 자차 속력(m/s)을 추정한다."""

    @property
    def window(self) -> SpeedWindowSpec: ...

    def estimate_speed(self, request: SpeedEstimationInput) -> Observation[float]: ...


@runtime_checkable
class MotionAidedSpeedPort(EstimateSpeedPort, Protocol):
    """캡처 시점마다 IMU로 전파하고, 늦은 영상 관측은 기준 프레임에 반영한다."""

    def predict(self, frame: CameraFrame) -> Observation[float] | None: ...

    def correct(
        self, anchor: Observation[float], reference: CameraFrame
    ) -> Observation[float] | None: ...
