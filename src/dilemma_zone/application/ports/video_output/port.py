"""원본 영상 프레임 출력 포트."""

from typing import Protocol

from dilemma_zone.application.ports.camera.dto import CameraFrame


class VideoSink(Protocol):
    """출력 순번과 앱 시계에 맞춘 원본 영상 프레임을 받는다.

    기본 실행에서는 출력 작업자가 호출하며, 밀리면 중간 순번을 건너뛸 수 있다.
    동기 실행에서는 호출이 끝난 뒤 입력을 계속 읽는다.
    """

    def write_frame(self, sequence: int, frame: CameraFrame) -> None: ...
