"""RGB·depth 카메라 입력 데이터."""

from dataclasses import dataclass
from math import isfinite

from dilemma_zone.application.ports.common.dto import ObservationMeta


@dataclass(frozen=True, slots=True, kw_only=True)
class RgbImage:
    """RGB 영상 데이터. 인코딩과 원본 영상 크기는 카메라 어댑터가 명시한다."""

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
    """RGB 픽셀에 정렬한 깊이 영상. 행 우선 uint16 little-endian 형식이다.

    원시값에 scale_m을 곱하면 카메라 광축 방향의 깊이(m)가 된다.
    원시값 0은 측정 불가를 뜻하며, 정지선까지의 거리 0으로 해석하지 않는다.

    Attributes:

        [데이터 보관]
        data:    패딩 없는 깊이 영상 바이트
        width:   RGB 영상과 대응하는 가로 픽셀 수
        height:  RGB 영상과 대응하는 세로 픽셀 수

        [깊이 해석]
        scale_m: 원시 깊이값 한 단위의 미터 환산값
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
    """같은 촬영 묶음의 RGB 영상과 RGB 좌표에 정렬한 depth 영상이다.

    카메라 어댑터가 시각 대응과 공간 정렬을 완료한 뒤 생성한다.
    meta는 촬영 묶음의 공통 시각·식별정보이며 calibration_id로 보정정보를 참조한다.
    버퍼는 RGB와 depth를 한 단위로 보관·전달·해제한다.

    Attributes:

        [촬영 정보]
        meta:  촬영 시각·프레임 ID·보정정보 참조

        [영상 데이터]
        rgb:   정지선·신호등 인식에 사용할 RGB 영상
        depth: RGB 영상의 픽셀과 대응하는 깊이 영상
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
