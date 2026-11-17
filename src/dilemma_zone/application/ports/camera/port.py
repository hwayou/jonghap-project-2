"""RGB·depth 카메라 입력 포트."""

from typing import Protocol

from dilemma_zone.application.ports.camera.dto import CameraFrame


class ReadCameraFramesPort(Protocol):
    """촬영 시각이 대응하는 RGB·depth 묶음을 읽는다. 빈 튜플은 새 입력 없음이다.

    카메라 어댑터가 depth를 원본 RGB 좌표에 정렬하고 CameraFrame으로 반환한다.
    깊이는 패딩 없는 uint16 little-endian 형식이며 scale_m으로 미터로 환산한다.
    공통 촬영 메타데이터의 calibration_id로 적용한 보정정보를 식별한다.
    RGB 또는 depth 취득 실패는 예외로 알리며, 이전 depth를 새 RGB에 붙이지 않는다.
    """

    def read_frames(self) -> tuple[CameraFrame, ...]: ...
