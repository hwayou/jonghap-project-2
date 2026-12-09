"""보드의 RGB-D 카메라 입력 어댑터 구현용 골격."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.camera.port import ReadCameraFramesPort


class BoardCamera(ReadCameraFramesPort):
    def __init__(self, context: AdapterContext) -> None:
        # TODO: context.options로 장치를 열고 세션 종료 시 닫도록 context.resources에 등록한다.
        raise NotImplementedError("보드 RGB-D 카메라 초기화")

    def read_frames(self) -> tuple[CameraFrame, ...]:
        # TODO: 같은 촬영 묶음의 RGB8과 RGB 좌표에 정렬한 uint16 깊이, scale_m을 담는다.
        # meta에는 세션·프레임 ID, origin="live", 보정 ID, 촬영·수신 시각을 담는다.
        # 장치 시계가 다르면 aligned_at에 앱 기준 촬영 시각을 담는다.
        # 새 프레임이 없으면 ()를 반환하고, 장치 오류나 불완전한 촬영 묶음은 예외로 알린다.
        raise NotImplementedError("보드 RGB-D 프레임 읽기")


def build(context: AdapterContext) -> BoardCamera:
    return BoardCamera(context)
