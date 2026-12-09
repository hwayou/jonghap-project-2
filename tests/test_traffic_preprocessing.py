import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simulation_fixtures import ManualClock, SyntheticCamera

from dilemma_zone.adapters.outbound.common.onnx_bundle import load_model_helper
from dilemma_zone.adapters.outbound.model_inference.traffic import onnx, tidl
from dilemma_zone.application.ports.common.dto import TimePoint
from dilemma_zone.settings import SignalTargetSettings


@unittest.skipUnless(find_spec("numpy") and find_spec("cv2"), "requires cpu-inference")
class TrafficPreprocessingTests(unittest.TestCase):
    def test_rgb8_path_matches_opencv_bgr_input_and_scale(self):
        import numpy as np

        helper = load_model_helper(
            Path(__file__).resolve().parents[1] / "models/traffic/traffic_v2_onnx_utils.py"
        )
        ctx = SimpleNamespace(model_id="traffic", signal_target=SignalTargetSettings(), replay_approach=None, options={})
        with patch.object(onnx, "load_bundle", return_value=(None, helper, "test")):
            adapters = (onnx.build(ctx), tidl.build(ctx))
        rng = np.random.default_rng(42)
        for width, height in ((1920, 1080), (960, 540), (641, 479), (31, 17), (1, 1)):
            with self.subTest(width=width, height=height):
                rgb = rng.integers(256, size=(height, width, 3), dtype=np.uint8)
                expected, scale = helper.prepare_input(rgb[..., ::-1], backend='cv2')
                frame = SimpleNamespace(rgb=SimpleNamespace(
                    encoding="rgb8", width=width, height=height, data=rgb.tobytes()
                ))
                for adapter in adapters:
                    actual, new_scale = adapter._prepare_input(SimpleNamespace(frame=frame))
                    self.assertEqual(new_scale, scale)
                    self.assertTrue(actual.flags.c_contiguous)
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_array_equal(actual, expected)

    def test_native_crop_skips_resize_and_tracks_detections_in_frame_coordinates(self):
        import numpy as np

        helper = load_model_helper(
            Path(__file__).resolve().parents[1] / "models/traffic/traffic_v2_onnx_utils.py"
        )
        session = Mock()
        ctx = SimpleNamespace(model_id="traffic", signal_target=SignalTargetSettings(),
                              replay_approach=None, options={"input_crop_origin": [240, 104]})
        with patch.object(onnx, "load_bundle", return_value=(session, helper, "test")):
            adapter = onnx.build(ctx)
        clock = ManualClock(TimePoint(clock_id="test", ns=1))
        meta = SyntheticCamera(clock, "test").read_frames()[0].meta
        image = np.random.default_rng(42).integers(256, size=(810, 1440, 3), dtype=np.uint8)
        rgb = SimpleNamespace(encoding="rgb8", width=1440, height=810, data=image.tobytes())
        request = SimpleNamespace(frame=SimpleNamespace(rgb=rgb, meta=meta), sequence=1)
        decoded = np.array([[470, 190, 490, 205]], dtype=np.float32), [0.9], [2]
        with patch("cv2.resize", side_effect=AssertionError), patch.object(helper, "decode", return_value=decoded):
            result = adapter.infer(request)
        tensor = session.run.call_args.args[1]["images"]
        np.testing.assert_array_equal(tensor[0], image[104:520, 240:1200, ::-1].transpose(2, 0, 1))
        self.assertEqual(result.detections[0].box_xyxy, (710, 294, 730, 309))
        self.assertEqual(result.target_index, 0)
        self.assertEqual(result.observations.signal.value.color, "green")
        rgb.width = 1000
        rgb.data = image[:, :1000].tobytes()
        with self.assertRaisesRegex(ValueError, "exceeds frame"):
            adapter.infer(request)
