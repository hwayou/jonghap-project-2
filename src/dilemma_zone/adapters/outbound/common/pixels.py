"""보드의 고정 크기 영상은 NEON으로, 다른 입력은 OpenCV로 양선형 축소한다."""

from importlib import import_module
from typing import Any

try:
    from dilemma_zone import _neon
except ImportError:
    _neon = None  # type: ignore[assignment]


def resize_rgb(image: Any, size: tuple[int, int], *, swap_rb: bool = False) -> Any:
    source, destination = (
        ((810, 1440, 3), (1280, 720)) if swap_rb else ((1080, 1920, 3), (1440, 810))
    )
    if (_neon is not None and size == destination and image.shape == source
            and image.dtype == "uint8" and image.flags.c_contiguous):
        np = import_module("numpy")
        result = np.empty((size[1], size[0], 3), dtype=np.uint8)
        _neon.resize_rgb(image, result, swap_rb)
        return result
    cv = import_module("cv2")
    resized = cv.resize(image, size, interpolation=cv.INTER_LINEAR)
    return cv.cvtColor(resized, cv.COLOR_RGB2BGR) if swap_rb else resized
