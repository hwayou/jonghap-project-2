import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from io import BytesIO
from threading import Event
from unittest.mock import patch

from dilemma_zone.adapters.outbound.camera._rgb_pool import RgbFramePool


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "requires replay")
class RgbPoolTests(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np

        self.pool = RgbFramePool(cv2)
        self.bgr = np.empty((37, 55, 3), np.uint8)
        self.bgr[:] = [11, 22, 33]
        self.expected = bytes([33, 22, 11]) * (37 * 55)

    def test_worker_retains_old_image_while_camera_reuses_other_slots(self):
        release = Event()
        image = self.pool.convert(self.bgr)

        def slow_reader(held):
            self.assertTrue(release.wait(5))
            return held.data

        with ThreadPoolExecutor(max_workers=1) as worker:
            result = worker.submit(slow_reader, image)
            del image
            try:
                for i in range(32):
                    self.bgr[:] = i
                    current = self.pool.convert(self.bgr)
                    self.assertEqual(current.data, bytes([i]) * len(self.expected))
            finally:
                release.set()
            self.assertEqual(result.result(), self.expected)

    def test_reuses_slot_only_after_last_image_reference_is_released(self):
        with patch("dilemma_zone.adapters.outbound.camera._rgb_pool.BytesIO", wraps=BytesIO) as allocate:
            first = self.pool.convert(self.bgr)
            queued = first
            del first
            second = self.pool.convert(self.bgr)
            self.assertEqual(allocate.call_count, 2)
            del queued
            third = self.pool.convert(self.bgr)
            self.assertEqual(allocate.call_count, 2)
            self.assertEqual(second.data, third.data)

    def test_raw_view_survives_slot_return_and_frame_size_change(self):
        image = self.pool.convert(self.bgr)
        view = memoryview(image.data)
        del image
        self.bgr[:] = 0
        replacement = self.pool.convert(self.bgr)
        self.assertEqual(replacement.data, bytes(len(self.expected)))
        del replacement
        small = self.pool.convert(self.bgr[:5, :9])
        self.assertEqual((small.width, small.height, small.data), (9, 5, bytes(9 * 5 * 3)))
        self.assertEqual(view, self.expected)
