import unittest
from contextlib import ExitStack
from importlib import import_module
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from unittest.mock import MagicMock, patch

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.adapters.outbound.camera import realsense
from dilemma_zone.application.ports.common.dto import TimePoint


@unittest.skipUnless(find_spec("numpy") and find_spec("cv2"), "requires OpenCV")
class RealSenseCameraTests(unittest.TestCase):
    def test_padded_yuyv_and_optional_aligned_metric_depth(self) -> None:
        import numpy as np

        for depth_enabled, rotate_180 in product((True, False), repeat=2):
            with (
                self.subTest(depth_enabled=depth_enabled, rotate_180=rotate_180),
                ExitStack() as stack,
            ):
                sdk = MagicMock()
                pipeline = sdk.pipeline.return_value
                frames = pipeline.wait_for_frames.return_value
                color = frames.get_color_frame.return_value
                color.get_width.return_value = color.get_height.return_value = 2
                color.get_stride_in_bytes.return_value = 6
                color.get_frame_number.return_value = 42
                color.get_frame_timestamp_domain.return_value = (
                    sdk.timestamp_domain.global_time
                )
                color.get_timestamp.return_value = 2000.0
                # SDK는 YUYV를 단일 채널 버퍼로 내보낼 수 있고 매 행에 패딩이 있을 수 있다.
                color.get_data.return_value = bytes(
                    [16, 128, 16, 128, 1, 2, 235, 128, 235, 128, 3, 4]
                )
                depth = sdk.align.return_value.process.return_value.get_depth_frame.return_value
                depth.get_data.return_value = np.array([[0, 12], [33, 40]], dtype="<u2")
                depth.get_units.return_value = 0.002
                clock = MagicMock()
                clock.now.return_value = TimePoint(clock_id="app", ns=1_000_000_000)
                ctx = AdapterContext(
                    session_id="live-test",
                    clock=clock,
                    config_dir=Path("."),
                    options={
                        "color_width": 2,
                        "color_height": 2,
                        "width": 2,
                        "height": 2,
                        "depth_enabled": depth_enabled,
                        **({"rotate_180": True} if rotate_180 else {}),
                    },
                    resources=stack,
                )
                with (
                    patch.object(
                        realsense,
                        "import_module",
                        side_effect=lambda name, sdk=sdk: (
                            sdk if name == "pyrealsense2" else import_module(name)
                        ),
                    ),
                    patch.object(realsense, "time_ns", return_value=2_010_000_000),
                ):
                    camera = realsense.build(ctx)
                    (frame,) = camera.read_frames()
                    self.assertEqual(camera.read_frames(), ())
                first, second = (255, 0) if rotate_180 else (0, 255)
                self.assertEqual(frame.rgb.data, bytes([first] * 6 + [second] * 6))
                expected_configuration = "2x2@15:rot180" if rotate_180 else "2x2@15"
                self.assertEqual(frame.meta.configuration_id, expected_configuration)
                self.assertEqual(frame.meta.origin, "live")
                self.assertEqual(
                    frame.meta.aligned_at, TimePoint(clock_id="app", ns=990_000_000)
                )
                if depth_enabled:
                    expected_depth = depth.get_data.return_value
                    if rotate_180:
                        expected_depth = expected_depth[::-1, ::-1]
                    self.assertEqual(frame.depth.data, expected_depth.tobytes())
                    self.assertEqual(frame.depth.scale_m, 0.002)
                else:
                    self.assertEqual(frame.depth.data, bytes(8))
                    self.assertEqual(
                        frame.meta.calibration_id, "rgb-only-depth-unavailable"
                    )
                    sdk.align.assert_not_called()
                self.assertEqual(
                    sdk.config.return_value.enable_stream.call_count, 1 + depth_enabled
                )
            pipeline.stop.assert_called_once()
