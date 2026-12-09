"""RGB·depth 카메라 입력 데이터."""

from dataclasses import dataclass
from math import isfinite

from dilemma_zone.application.ports.common.dto import ObservationMeta


@dataclass(frozen=True, slots=True, kw_only=True, weakref_slot=True)
class RgbImage:
    """원본 영상의 크기와 인코딩을 담는다. rgb8은 픽셀당 3바이트를 연속으로 저장한다."""

    data: bytes
    encoding: str
    width: int
    height: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.data, bytes)
            or not self.data
            or not self.encoding.strip()
        ):
            raise ValueError("an RGB image requires immutable bytes and an encoding")
        if any(type(v) is not int or v <= 0 for v in (self.width, self.height)):
            raise ValueError("image dimensions must be positive integers")
        if self.encoding == "rgb8" and len(self.data) != self.width * self.height * 3:
            raise ValueError("rgb8 requires packed three-channel pixels")


@dataclass(frozen=True, slots=True, kw_only=True)
class DepthImage:
    """RGB 픽셀에 맞춘 깊이값을 행 순서대로 저장한다.

    각 값은 리틀 엔디언 uint16이며 행 사이에 패딩이 없다. 원시값에 scale_m을
    곱하면 카메라 광축 방향의 깊이(m)를 얻는다. 원시값 0은 측정 불가를 뜻한다.
    """

    data: bytes
    width: int
    height: int
    scale_m: float

    def __post_init__(self) -> None:
        if any(type(v) is not int or v <= 0 for v in (self.width, self.height)):
            raise ValueError("depth dimensions must be positive integers")
        if (
            not isinstance(self.data, bytes)
            or len(self.data) != self.width * self.height * 2
        ):
            raise ValueError("depth requires packed immutable uint16 pixels")
        if (
            isinstance(self.scale_m, bool)
            or not isfinite(self.scale_m)
            or self.scale_m <= 0
        ):
            raise ValueError("depth scale must be finite and positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraFrame:
    """같은 촬영 묶음의 RGB 영상과 깊이 영상을 한 프레임으로 다룬다.

    두 영상은 크기가 같고 같은 좌표의 픽셀이 서로 대응해야 한다.
    meta에 공통 촬영 시각과 프레임 ID를 담고 calibration_id에 보정 정보를 지정한다.
    """

    meta: ObservationMeta
    rgb: RgbImage
    depth: DepthImage

    def __post_init__(self) -> None:
        if not isinstance(self.rgb, RgbImage) or not isinstance(self.depth, DepthImage):
            raise ValueError("a camera frame requires RGB and depth images")
        if (self.rgb.width, self.rgb.height) != (self.depth.width, self.depth.height):
            raise ValueError("depth must be aligned to the RGB image dimensions")
        if self.meta.calibration_id is None or not self.meta.calibration_id.strip():
            raise ValueError("a camera frame requires a calibration reference")
