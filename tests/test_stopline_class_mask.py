import unittest
from importlib.util import find_spec
from pathlib import Path

from dilemma_zone.adapters.outbound.common.onnx_bundle import load_model_helper


@unittest.skipUnless(find_spec("numpy") and find_spec("PIL"), "requires cpu-inference")
class StoplineClassMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np

        cls.np = np
        cls.helper = load_model_helper(
            Path(__file__).resolve().parents[1] / "models/stopline/stopline71621_onnx_utils.py"
        )

    def test_ties_negative_scores_and_noncontiguous_input(self):
        np = self.np
        logits = np.zeros((1, 3, 416, 1920), dtype=np.float32)[..., ::2]
        scores = [
            (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1),
            (-5, -1, -3), (-2, -4, -1), (-1, -2, -3),
        ]
        logits[0, :, 0, :len(scores)] = np.asarray(scores).T
        logits[:, 2, 408:] = 10
        classes = self.helper.class_mask(logits)
        self.assertEqual(classes.shape, (408, 960))
        self.assertEqual(classes.dtype, np.uint8)
        self.assertEqual(classes[0, :len(scores)].tolist(), [0, 0, 1, 0, 1, 2, 0])
        expected = logits[0, :, :408].argmax(axis=0).astype(np.uint8)
        np.testing.assert_array_equal(classes, expected)
        np.testing.assert_array_equal(self.helper.postprocess(logits), self.helper.to_original(expected))

    def test_contiguous_scores_match_reference_including_ties(self):
        np = self.np
        scores = np.random.default_rng(93).integers(-3, 4, (1, 3, 416, 960)).astype(np.float32)
        np.testing.assert_array_equal(
            self.helper.class_mask(scores), scores[0, :, :408].argmax(axis=0)
        )

    def test_invalid_shape_and_nonfinite_padding_are_rejected(self):
        np = self.np
        logits = np.zeros((1, 3, 416, 960), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Expected finite"):
            self.helper.class_mask(logits[:, :2])
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "Expected finite"):
                logits[0, 0, -1, -1] = bad
                self.helper.class_mask(logits)
