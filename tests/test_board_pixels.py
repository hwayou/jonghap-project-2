import unittest
from importlib.util import find_spec

from dilemma_zone.adapters.outbound.common.pixels import resize_rgb


@unittest.skipUnless(find_spec("numpy") and find_spec("cv2"), "requires OpenCV")
class BoardPixelsTests(unittest.TestCase):
    def test_camera_and_hud_match_opencv_on_edges_and_all_channels(self):
        import cv2
        import numpy as np

        rng = np.random.default_rng(129)
        for width, height, size, swap in (
            (1920, 1080, (1440, 810), False),
            (1440, 810, (1280, 720), True),
            (17, 13, (16, 12), True),
        ):
            padded = rng.integers(0, 256, (height, width + 1, 3), dtype=np.uint8)
            for image in (padded[:, :width], padded[:, :width].copy()):
                with self.subTest(size=size, contiguous=image.flags.c_contiguous):
                    expected = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
                    if swap:
                        expected = cv2.cvtColor(expected, cv2.COLOR_RGB2BGR)
                    np.testing.assert_array_equal(resize_rgb(image, size, swap_rb=swap), expected)
