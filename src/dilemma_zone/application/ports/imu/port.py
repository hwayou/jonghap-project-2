"""IMU 표본 입력 포트."""

from typing import Protocol

from dilemma_zone.application.ports.imu.dto import ImuSample


class ReadImuSamplesPort(Protocol):
    """UC-01A reads IMU samples; an empty tuple means no new samples."""

    def read_samples(self) -> tuple[ImuSample, ...]: ...
