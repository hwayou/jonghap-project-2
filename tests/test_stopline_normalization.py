import unittest
from importlib.util import find_spec
from pathlib import Path

from dilemma_zone.adapters.outbound.common.onnx_bundle import load_model_helper


@unittest.skipUnless(find_spec("numpy") and find_spec("PIL"), "requires cpu-inference")
class StoplineNormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helper = load_model_helper(
            Path(__file__).resolve().parents[1] / "models/stopline/stopline71621_onnx_utils.py"
        )

    def test_pixel_values_modes_and_layout_match_training_formula(self):
        import numpy as np
        from PIL import Image

        h = self.helper
        width, height = h.INPUT_WH
        values = np.arange(width * height, dtype=np.uint32).reshape(height, width)
        rgb = np.stack((values, values + 1, values + 73), axis=-1).astype(np.uint8)
        for mode in ("RGB", "RGBA", "L", "P"):
            with self.subTest(mode=mode):
                canvas = Image.fromarray(rgb).convert(mode)
                pixels = np.asarray(canvas.convert("RGB"), dtype=np.float32) / np.float32(255)
                reference = np.ascontiguousarray(((pixels - h.MEAN) / h.STD).transpose(2, 0, 1)[None])
                tensor = h.prepared_tensor(canvas)
                self.assertEqual(tensor.shape, (1, 3, height, width))
                self.assertEqual(tensor.dtype, np.float32)
                self.assertTrue(tensor.flags.c_contiguous)
                np.testing.assert_array_equal(tensor.view(np.uint8), reference.view(np.uint8))
                tensor.fill(0)
                np.testing.assert_array_equal(h.prepared_tensor(canvas), reference)

    def test_rejects_wrong_canvas_size(self):
        from PIL import Image

        with self.assertRaisesRegex(ValueError, "960x416"):
            self.helper.prepared_tensor(Image.new("RGB", (416, 960)))


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy") and find_spec("PIL"), "requires inference")
class StoplineRuntimeTests(unittest.TestCase):
    def test_both_backends_feed_the_same_lut_tensor_and_preserve_published_masks(self):
        import cv2
        import numpy as np
        from PIL import Image
        from types import SimpleNamespace
        from unittest.mock import patch

        from dilemma_zone.adapters.outbound.model_inference.stopline import onnx, tidl
        from dilemma_zone.application.ports.common.dto import TimePoint

        helper = load_model_helper(
            Path(__file__).resolve().parents[1] / "models/stopline/stopline71621_onnx_utils.py"
        )
        image = np.random.default_rng(42).integers(256, size=(1080, 1920, 3), dtype=np.uint8)
        now = TimePoint(clock_id="test", ns=0)
        meta = SimpleNamespace(record_id="frame-1", aligned_at=now)
        ctx = SimpleNamespace(model_id="stopline", replay_approach=None)
        for build in (onnx.build, tidl.build):
            with self.subTest(factory=build):
                inputs = []

                class Session:
                    def get_inputs(self):
                        return [SimpleNamespace(name="images")]

                    def run(self, _, feed):
                        x = feed["images"]
                        inputs.append((id(x), x.copy()))
                        return [x]

                with patch.object(onnx, "load_bundle", return_value=(Session(), helper, "test")):
                    adapter = build(ctx)
                outputs = []
                for source, crop in (
                    (image, (320, 536, 1600, 1080)),
                    (255 - image, (320, 536, 1600, 1080)),
                    (image[:810, :1440], (240, 402, 1200, 810)),
                    (image[:720, :1280], (213, 357, 1067, 720)),
                    (image, (320, 536, 1600, 1080)),
                ):
                    height, width = source.shape[:2]
                    rgb = SimpleNamespace(width=width, height=height, encoding="rgb8", data=source.tobytes())
                    request = SimpleNamespace(sequence=1, frame=SimpleNamespace(rgb=rgb, meta=meta))
                    if (width, height) == (1440, 810):
                        with (
                            patch.object(cv2, "resize", side_effect=AssertionError),
                            patch.object(Image.Image, "resize", side_effect=AssertionError),
                        ):
                            result = adapter.infer(request)
                    else:
                        result = adapter.infer(request)
                    self.assertEqual((result.width, result.height), (width, height))
                    canvas = np.full((416, 960, 3), helper.PAD_RGB, np.uint8)
                    x0, y0, x1, y1 = crop
                    canvas[:408] = cv2.resize(source[y0:y1, x0:x1], helper.CONTENT_WH,
                                               interpolation=cv2.INTER_AREA)
                    expected = (canvas.astype(np.float32) / np.float32(255) - helper.MEAN) / helper.STD
                    expected = np.ascontiguousarray(expected.transpose(2, 0, 1)[None])
                    np.testing.assert_array_equal(inputs[-1][1].view(np.uint8), expected.view(np.uint8))
                    self.assertTrue(inputs[-1][1].flags.c_contiguous)
                    mask = np.zeros((height, width), np.uint8)
                    classes = Image.fromarray(helper.class_mask(expected))
                    mask[y0:y1, x0:x1] = np.asarray(classes.resize((x1-x0, y1-y0), Image.Resampling.NEAREST))
                    outputs.append((result.mask, mask.tobytes()))
                self.assertEqual(inputs[0][0], inputs[1][0])
                self.assertNotEqual(outputs[0][0], outputs[1][0])
                for snapshot, expected_mask in outputs:
                    self.assertIsInstance(snapshot, bytes)
                    self.assertEqual(snapshot, expected_mask)

    def test_bad_geometry_and_reference_restore_fallback(self):
        import numpy as np
        from unittest.mock import patch

        helper = load_model_helper(
            Path(__file__).resolve().parents[1] / "models/stopline/stopline71621_onnx_utils.py"
        )
        from dilemma_zone.adapters.outbound.model_inference.stopline._pixels import StopLineProcessor

        with patch.object(StopLineProcessor, "_matches_pillow", return_value=False):
            processor = StopLineProcessor(helper, helper.ORIGINAL_WH)
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            StopLineProcessor(helper, (640, 480))
        with self.assertRaisesRegex(ValueError, "1920x1080"):
            processor.input_tensor(np.zeros((720, 1280, 3), np.uint8))
        scores = np.random.default_rng(10).random((1, 3, 416, 960), dtype=np.float32)
        self.assertEqual(processor.mask_bytes(scores), helper.postprocess(scores).tobytes())
