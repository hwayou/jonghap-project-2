"""공유 모델 메타데이터로 정지선 입력 텐서와 원본 마스크를 만든다."""

from types import ModuleType
from typing import Any


def input_region(helper: ModuleType, width: int, height: int) -> tuple[int, int, int, int]:
    ref_width, ref_height = helper.ORIGINAL_WH
    if width * ref_height != height * ref_width:
        raise ValueError(
            f"Expected a front-camera frame with the {ref_width}x{ref_height} aspect ratio, "
            f"got {width}x{height}"
        )
    scale = height / ref_height
    x0, y0, x1, y1 = helper.CROP_XYXY
    return round(x0 * scale), round(y0 * scale), round(x1 * scale), round(y1 * scale)


class StopLineProcessor:
    """앱의 한 추론 세션이 재사용하는 입력 텐서와 원본 크기 마스크."""

    def __init__(self, helper: ModuleType, frame_size: tuple[int, int]) -> None:
        import cv2
        import numpy as np

        self._helper = helper
        self._cv2 = cv2
        width, height = frame_size
        self.frame_size = frame_size
        self.pixel_scale = height / helper.ORIGINAL_WH[1]
        self._crop = input_region(helper, width, height)
        values = np.arange(256, dtype=np.float32)[None, :]
        self._lut = np.ascontiguousarray(
            (values / np.float32(255) - helper.MEAN[:, None]) / helper.STD[:, None]
        )
        width, height = helper.INPUT_WH
        self._tensor = np.empty((1, 3, height, width), dtype=np.float32)
        self._tensor[:] = self._lut[np.arange(3), helper.PAD_RGB].reshape(1, 3, 1, 1)
        x0, y0, x1, y1 = self._crop
        self._full_mask = np.zeros(frame_size[::-1], dtype=np.uint8)
        self._roi = self._full_mask[y0:y1, x0:x1]
        self._roi_size = (x1 - x0, y1 - y0)
        self._needs_resize = self._roi_size != helper.CONTENT_WH
        self._exact_resize = self._needs_resize and self._matches_pillow()

    def _matches_pillow(self) -> bool:
        import numpy as np
        from PIL import Image

        if not hasattr(self._cv2, "INTER_NEAREST_EXACT"):
            return False
        # 입력 픽셀 번호의 각 바이트로 모든 출력 좌표의 대응을 한 번 확인한다.
        width, height = self._helper.CONTENT_WH
        indices = np.arange(width * height, dtype=np.uint32).reshape(height, width)
        for shift in range(0, (indices.size - 1).bit_length(), 8):
            probe = (indices >> shift).astype(np.uint8)
            expected = Image.fromarray(probe).resize(self._roi_size, Image.Resampling.NEAREST)
            self._cv2.resize(
                probe, self._roi_size, dst=self._roi, interpolation=self._cv2.INTER_NEAREST_EXACT
            )
            if not np.array_equal(self._roi, np.asarray(expected)):
                return False
        return True

    def input_tensor(self, frame_rgb: Any) -> Any:
        """같은 세션의 다음 호출 전까지 유효한 입력 텐서를 반환한다."""
        width, height = self.frame_size
        if frame_rgb.shape[:2] != (height, width):
            raise ValueError(f"Expected a {width}x{height} front-camera frame")
        x0, y0, x1, y1 = self._crop
        small = frame_rgb[y0:y1, x0:x1]
        if self._needs_resize:
            small = self._cv2.resize(small, self._helper.CONTENT_WH, interpolation=self._cv2.INTER_AREA)
        width, height = self._helper.CONTENT_WH
        for c, channel in enumerate(self._cv2.split(small)):
            self._cv2.LUT(channel, self._lut[c], dst=self._tensor[0, c, :height, :width])
        return self._tensor

    def mask_bytes(self, logits: Any) -> bytes:
        classes = self._helper.class_mask(logits)
        if not self._needs_resize:
            self._roi[:] = classes
        elif not self._exact_resize:
            from PIL import Image

            restored = Image.fromarray(classes).resize(self._roi_size, Image.Resampling.NEAREST)
            self._roi[:] = restored
        else:
            self._cv2.resize(
                classes, self._roi_size, dst=self._roi, interpolation=self._cv2.INTER_NEAREST_EXACT
            )
        return self._full_mask.tobytes()
