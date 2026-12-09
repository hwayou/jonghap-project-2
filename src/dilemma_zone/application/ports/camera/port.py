"""RGB·depth 카메라 입력 포트."""

from typing import Protocol

from dilemma_zone.application.ports.camera.dto import CameraFrame


class ReadCameraFramesPort(Protocol):
    """같은 촬영 묶음의 RGB 영상과 깊이 영상을 읽는다.

    어댑터는 깊이 영상을 원본 RGB 좌표에 맞추고 보정 정보를 calibration_id로
    지정한다. meta에 촬영 시각과 수신 시각을 담고, 촬영 시계와 앱의 시계가
    다르면 공통 시계로 환산한 촬영 시각도 제공한다.

    아직 새 프레임이 없으면 빈 튜플을 반환한다. 유한한 입력이 끝나면
    EOFError를 발생시킨다. 어느 한쪽 영상을 얻지 못하면 오류를 알린다.
    """

    def read_frames(self) -> tuple[CameraFrame, ...]: ...
