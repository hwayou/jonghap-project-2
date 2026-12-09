"""RealSense의 동기화된 RGB와 깊이 영상을 앱 입력 좌표계로 변환한다."""

from importlib import import_module
from time import time_ns
from typing import Any

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.camera.dto import CameraFrame, DepthImage, RgbImage
from dilemma_zone.application.ports.common.dto import ObservationMeta, TimePoint

from ..common.pixels import resize_rgb
from ._accelerometer import RealSenseAccelerometer


class RealSenseCamera:
    def __init__(self, context: AdapterContext) -> None:
        self.rs = import_module("pyrealsense2")
        self.cv = import_module("cv2")
        self.np = import_module("numpy")
        self.clock = context.clock
        self.session_id = context.session_id

        def dimension(name: str, default: int) -> int:
            value = context.options.get(name, default)
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"adapter_options.camera.{name} must be a positive integer"
                )
            return value

        color_size = dimension("color_width", 1920), dimension("color_height", 1080)
        depth_size = dimension("depth_width", 640), dimension("depth_height", 360)
        self.width = dimension("width", 1440)
        self.height = dimension("height", 810)
        fps = dimension("fps", 15)
        rotate_180 = context.options.get("rotate_180", False)
        if not isinstance(rotate_180, bool):
            raise ValueError("adapter_options.camera.rotate_180 must be a boolean")
        self.rotate_180 = rotate_180
        if self.width * color_size[1] != self.height * color_size[0]:
            raise ValueError(
                "camera output must preserve the color stream aspect ratio"
            )
        config = self.rs.config()
        config.enable_stream(
            self.rs.stream.color, *color_size, self.rs.format.yuyv, fps
        )
        depth_enabled = context.options.get("depth_enabled", True)
        if not isinstance(depth_enabled, bool):
            raise ValueError("adapter_options.camera.depth_enabled must be a boolean")
        self.unavailable_depth = None
        if depth_enabled:
            config.enable_stream(
                self.rs.stream.depth, *depth_size, self.rs.format.z16, fps
            )
            self.align = self.rs.align(self.rs.stream.color)
        else:
            # 깊이 0은 카메라 포트에서 측정 불가를 뜻한다.
            self.unavailable_depth = DepthImage(
                width=self.width,
                height=self.height,
                scale_m=0.001,
                data=bytes(self.width * self.height * 2),
            )
        self.pipeline = self.rs.pipeline()
        profile = self.pipeline.start(config)
        context.resources.callback(self.pipeline.stop)
        self.device = profile.get_device()
        self.resources = context.resources
        serial = self.device.get_info(self.rs.camera_info.serial_number)
        self.provider = f"realsense:{serial}"
        self.calibration = (
            f"{self.provider}:factory-depth-to-color:{color_size[0]}x{color_size[1]}"
        )
        if not depth_enabled:
            self.calibration = "rgb-only-depth-unavailable"
        self.configuration = f"{self.width}x{self.height}@{fps}"
        if self.rotate_180:
            self.configuration += ":rot180"
        self.last_number: int | None = None

    def open_accelerometer(self) -> RealSenseAccelerometer:
        return RealSenseAccelerometer(
            self.rs, self.device, self.clock, self.session_id, self.provider, self.resources
        )

    def read_frames(self) -> tuple[CameraFrame, ...]:
        frames = self.pipeline.wait_for_frames(5000)
        received = self.clock.now()
        host_ns = time_ns()
        color = frames.get_color_frame()
        if not color:
            raise OSError("RealSense frameset is missing color")
        number = color.get_frame_number()
        if number == self.last_number:
            return ()
        domain = color.get_frame_timestamp_domain()
        if domain not in (
            self.rs.timestamp_domain.global_time,
            self.rs.timestamp_domain.system_time,
        ):
            raise OSError(
                f"RealSense color timestamp is not synchronized to host time: {domain}"
            )
        source = TimePoint(
            clock_id=f"{self.provider}:{domain}", ns=round(color.get_timestamp() * 1e6)
        )
        age_ns = max(0, host_ns - source.ns)
        aligned_at = TimePoint(
            clock_id=received.clock_id, ns=max(0, received.ns - age_ns)
        )
        height, width = color.get_height(), color.get_width()
        rows = self.np.frombuffer(color.get_data(), self.np.uint8).reshape(
            height, color.get_stride_in_bytes()
        )
        yuyv = rows[:, : width * 2].reshape(height, width, 2)
        size = self.width, self.height
        rgb = resize_rgb(
            self.cv.cvtColor(yuyv, self.cv.COLOR_YUV2RGB_YUY2),
            size,
        )
        if self.rotate_180:
            self.cv.rotate(rgb, self.cv.ROTATE_180, dst=rgb)
        self.last_number = number
        return (
            CameraFrame(
                meta=ObservationMeta(
                    session_id=self.session_id,
                    record_id=f"frame-{number}",
                    provider_id=self.provider,
                    source_at=source,
                    received_at=received,
                    aligned_at=aligned_at,
                    origin="live",
                    configuration_id=self.configuration,
                    calibration_id=self.calibration,
                ),
                rgb=RgbImage(
                    width=self.width,
                    height=self.height,
                    encoding="rgb8",
                    data=rgb.tobytes(),
                ),
                depth=self._depth_image(frames),
            ),
        )

    def _depth_image(self, frames: Any) -> DepthImage:
        if self.unavailable_depth is not None:
            return self.unavailable_depth
        if not frames.get_depth_frame():
            raise OSError("RealSense frameset is missing depth")
        depth = self.align.process(frames).get_depth_frame()
        if not depth:
            raise OSError("RealSense depth alignment failed")
        z16 = self.cv.resize(
            self.np.asanyarray(depth.get_data()),
            (self.width, self.height),
            interpolation=self.cv.INTER_NEAREST_EXACT,
        )
        if self.rotate_180:
            self.cv.rotate(z16, self.cv.ROTATE_180, dst=z16)
        return DepthImage(
            width=self.width,
            height=self.height,
            scale_m=depth.get_units(),
            data=z16.astype("<u2", copy=False).tobytes(),
        )


build = RealSenseCamera
