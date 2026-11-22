import unittest
from contextlib import ExitStack
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch

from simulation_fixtures import ManualClock, SyntheticCamera

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.adapters.outbound.speed._flexinet import FlexiNetSpeed
from dilemma_zone.application.ports.common.dto import TimePoint
from dilemma_zone.application.ports.speed.dto import (
    CenterFrameSpeed,
    SpeedEstimationInput,
)


@unittest.skipUnless(find_spec("numpy") and find_spec("PIL"), "requires cpu-inference")
class FlexiNetCacheTests(unittest.TestCase):
    def test_overlapping_and_skipped_windows_reuse_only_matching_samples(self) -> None:
        np = import_module("numpy")
        session = Mock()
        session.get_inputs.return_value = [Mock(shape=[1, 13, 1, 64, 64])]
        session.get_inputs.return_value[0].name = "frames"
        session.run.return_value = [np.array([[1.0]])]
        clock = ManualClock(TimePoint(clock_id="clock", ns=0))
        camera = SyntheticCamera(clock, "session")
        frames = [camera.read_frames()[0] for _ in range(30)]
        with TemporaryDirectory() as tmp, ExitStack() as resources:
            path = Path(tmp) / "model.onnx"
            path.touch()
            context = AdapterContext(
                session_id="session",
                clock=clock,
                config_dir=path.parent,
                options={"model_path": str(path)},
                resources=resources,
            )
            with patch(
                "dilemma_zone.adapters.outbound.speed._flexinet.create_session",
                return_value=session,
            ):
                adapter = FlexiNetSpeed(context)
            reference: list[Any] = [adapter._prepare_sample(f.rgb) for f in frames]
            with patch.object(
                adapter, "_prepare_sample", wraps=adapter._prepare_sample
            ) as prepare:
                for start, misses in (
                    (0, 13),
                    (1, 1),
                    (3, 2),
                    (3, 0),
                    (17, 13),
                    (0, 13),
                ):
                    prepare.reset_mock()
                    request = SpeedEstimationInput(
                        frames=tuple(frames[start : start + 13])
                    )
                    speed = adapter.estimate_speed(request)
                    assert isinstance(speed, CenterFrameSpeed)
                    self.assertEqual(speed.lookahead_ns, 3_000_000_000)
                    self.assertEqual(prepare.call_count, misses)
                    self.assertEqual(
                        speed.meta.source_at, request.reference_frame.meta.source_at
                    )
                    tensor = session.run.call_args.args[1]["frames"]
                    expected = np.stack(reference[start : start + 13])[None, :, None]
                    np.testing.assert_array_equal(tensor, expected)
