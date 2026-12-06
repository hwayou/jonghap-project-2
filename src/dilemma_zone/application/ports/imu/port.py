"""IMU 표본 입력 포트."""

from typing import Protocol

from dilemma_zone.application.ports.common.dto import Observation
from dilemma_zone.application.ports.imu.dto import ImuSample, Vector3


class ReadAccelerationsPort(Protocol):
    """카메라와 세션·공급원 ID를 공유하는 내장 가속도 표본(m/s²)을 한 번씩 반환한다."""

    def read_accelerations(self) -> tuple[Observation[Vector3], ...]: ...


class ReadImuSamplesPort(Protocol):
    """새 IMU 표본을 읽는다. 새 표본이 없으면 빈 튜플을 반환한다.

    측정 시각과 수신 시각을 meta에 담는다. 측정 시계가 앱의 시계와 다르면
    공통 시계로 환산한 측정 시각도 제공한다. 조회에 실패하면 예외를 일으킨다.
    """

    def read_samples(self) -> tuple[ImuSample, ...]: ...
