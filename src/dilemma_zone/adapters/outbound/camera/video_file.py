"""로컬 녹화 파일을 카메라 프레임으로 제공한다."""

from importlib import import_module
from math import isfinite
from pathlib import Path

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.camera.dto import CameraFrame, DepthImage, RgbImage
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import ObservationMeta, TimePoint

from ..clock._replay import ReplayFrameClock

VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"}


def is_video_path(selection: str) -> bool:
    """어댑터 소스 파일과 구별해 재생할 영상 경로를 고른다."""
    return not selection.endswith(".py") and (
        "/" in selection or Path(selection).suffix.lower() in VIDEO_SUFFIXES
    )


class VideoFileCamera:
    def __init__(
        self, selection: str, clock: ClockPort, *, config_dir: Path, session_id: str
    ) -> None:
        path = config_dir / Path(selection).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {path}")
        try:
            self._cv2 = import_module("cv2")
        except ImportError as exc:
            raise RuntimeError(
                "영상 파일 재생에는 프로젝트의 replay 옵션을 설치하세요"
            ) from exc

        self._path = path
        self._clock = clock
        self._session_id = session_id
        self._sequence = 0
        self._depth: DepthImage | None = None
        self._capture = self._cv2.VideoCapture(str(path))
        try:
            if not self._capture.isOpened():
                raise OSError(f"영상 파일을 열 수 없습니다: {path}")
            self._fps = float(self._capture.get(self._cv2.CAP_PROP_FPS))
            if not isfinite(self._fps) or self._fps <= 0:
                raise ValueError(f"영상 FPS를 확인할 수 없습니다: {path}")
        except BaseException:
            self.close()
            raise

    def read_frames(self) -> tuple[CameraFrame, ...]:
        ok, bgr = self._capture.read()
        if not ok:
            if self._sequence == 0:
                raise OSError(f"영상의 첫 프레임을 읽을 수 없습니다: {self._path}")
            raise EOFError

        source = TimePoint(
            clock_id=f"video:{self._session_id}",
            ns=round(self._sequence * 1_000_000_000 / self._fps),
        )
        received = (
            source if isinstance(self._clock, ReplayFrameClock) else self._clock.now()
        )
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        height, width = map(int, rgb.shape[:2])
        depth = self._depth
        if depth is None or (depth.width, depth.height) != (width, height):
            depth = DepthImage(
                width=width,
                height=height,
                data=bytes(width * height * 2),
                scale_m=0.001,
            )
            self._depth = depth
        frame = CameraFrame(
            meta=ObservationMeta(
                session_id=self._session_id,
                record_id=f"frame-{self._sequence + 1}",
                provider_id="video-file",
                source_at=source,
                received_at=received,
                aligned_at=received,
                origin="replay",
                configuration_id=self._path.name,
                calibration_id="rgb-only-depth-unavailable",
            ),
            rgb=RgbImage(
                width=width, height=height, data=rgb.tobytes(), encoding="rgb8"
            ),
            depth=depth,
        )
        if isinstance(self._clock, ReplayFrameClock):
            self._clock.advance_to(source)
        self._sequence += 1
        return (frame,)

    def close(self) -> None:
        self._capture.release()

    @property
    def reported_frame_count(self) -> int | None:
        """컨테이너가 제공하는 전체 프레임 수. 프레임 수가 불명이면 None."""
        count = self._capture.get(self._cv2.CAP_PROP_FRAME_COUNT)
        return int(count) if isfinite(count) and count > 0 else None


def build(context: AdapterContext) -> VideoFileCamera:
    path = context.options.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError(
            "동영상 파일 경로를 [adapter_options.camera].path에 지정하세요"
        )
    camera = VideoFileCamera(
        path,
        context.clock,
        config_dir=context.config_dir,
        session_id=context.session_id,
    )
    context.resources.callback(camera.close)
    return camera
