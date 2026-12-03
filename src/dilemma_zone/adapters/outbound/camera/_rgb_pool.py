"""영상 리더가 RGB 프레임의 저장 공간을 빌리고 반납한다."""

from io import SEEK_END, BytesIO
from threading import Lock
from typing import Any
from weakref import finalize

from dilemma_zone.application.ports.camera.dto import RgbImage


class RgbFramePool:
    def __init__(self, cv2: Any) -> None:
        import numpy as np

        self._np = np
        self._cv2 = cv2
        self._lock = Lock()
        self._idle: list[BytesIO] = []

    def _release(self, slot: BytesIO) -> None:
        with self._lock:
            # 창이나 속도 추정기가 한꺼번에 반납해도 여분 메모리는 제한한다.
            if len(self._idle) < 2:
                self._idle.append(slot)

    def convert(self, bgr: Any) -> RgbImage:
        height, width = map(int, bgr.shape[:2])
        size = width * height * 3
        with self._lock:
            slot = self._idle.pop() if self._idle else None
        if slot is None or slot.seek(0, SEEK_END) != size:
            slot = BytesIO(bytes(size))

        # getbuffer()의 쓰기 권한은 이 블록에서만 유지한다. getvalue()가 반환한
        # bytes를 외부 소비자가 따로 보관해도 BytesIO는 그 스냅샷을 보존한다.
        with slot.getbuffer() as writable:
            destination = self._np.ndarray(
                (height, width, 3), dtype=self._np.uint8, buffer=writable
            )
            self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB, dst=destination)
            del destination
        image = RgbImage(
            width=width, height=height, data=slot.getvalue(), encoding="rgb8"
        )
        finalize(image, self._release, slot)
        return image
