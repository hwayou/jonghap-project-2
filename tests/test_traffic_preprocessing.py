import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dilemma_zone.adapters.outbound.common.onnx_bundle import load_model_helper
from dilemma_zone.adapters.outbound.model_inference.traffic import onnx, tidl
from dilemma_zone.settings import SignalTargetSettings


@unittest.skipUnless(find_spec("numpy") and find_spec("cv2"), "requires cpu-inference")
class TrafficPreprocessingTests(unittest.TestCase):
    def test_rgb8_path_matches_opencv_bgr_input_and_scale(self):
        import numpy as np

        helper = load_model_helper(
            Path(__file__).resolve().parents[1] / "models/traffic/traffic_v2_onnx_utils.py"
        )
        ctx = SimpleNamespace(model_id="traffic", signal_target=SignalTargetSettings(), replay_approach=None)
        with patch.object(onnx, "load_bundle", return_value=(None, helper, "test")):
            adapters = (onnx.build(ctx), tidl.build(ctx))
        rng = np.random.default_rng(42)
        for width, height in ((1920, 1080), (641, 479), (31, 17), (1, 1)):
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
