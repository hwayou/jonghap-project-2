import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from threading import Barrier, Event, Lock
from typing import cast

from dilemma_zone.adapters.simulation import (
    InjectedModel,
    ManualClock,
    MemoryEvidence,
    ReplayObservations,
    SyntheticCamera,
    SyntheticImu,
    injected_models,
    synthetic_observations,
)
from dilemma_zone.application.inference_input_buffer import (
    InferenceInputBuffer,
    SensorInputs,
)
from dilemma_zone.application.ports.camera.dto import CameraFrame, DepthImage, RgbImage
from dilemma_zone.application.ports.common.dto import (
    ObservationMeta,
    SignalColor,
    TimePoint,
)
from dilemma_zone.application.ports.imu.dto import ImuSample, Vector3
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    ModelResult,
    PerceptionObservations,
)
from dilemma_zone.application.state_store import DrivingStateStore
from dilemma_zone.application.use_cases.collect_hardware import CollectHardwareService
from dilemma_zone.application.use_cases.infer_models import InferModelsService


def present[T](value: T | None) -> T:
    assert value is not None
    return value


def meta(name: str, ns: int) -> ObservationMeta:
    at = TimePoint(clock_id="clock", ns=ns)
    return ObservationMeta(
        session_id="session",
        record_id=name,
        provider_id="test-sensor",
        source_at=at,
        aligned_at=at,
        received_at=at,
        origin="synthetic",
        calibration_id="test-camera-v1",
    )


def frame(sequence: int, ns: int) -> CameraFrame:
    return CameraFrame(
        meta=meta(f"frame-{sequence}", ns),
        rgb=RgbImage(data=b"\x00\x00\x00", encoding="rgb8", width=1, height=1),
        depth=DepthImage(data=b"\xe8\x03", width=1, height=1, scale_m=0.001),
    )


def imu(sequence: int, ns: int) -> ImuSample:
    return ImuSample(
        meta=meta(f"imu-{sequence}", ns),
        acceleration_mps2=Vector3(x=1.0, y=2.0, z=3.0),
        angular_velocity_rad_s=Vector3(x=0.1, y=0.2, z=0.3),
    )


def buffer(
    *, max_frames: int = 4, max_imu: int = 8, active: int = 2
) -> InferenceInputBuffer:
    return InferenceInputBuffer(
        session_id="session",
        clock_id="clock",
        model_ids=("one", "two"),
        max_frames=max_frames,
        max_imu_samples=max_imu,
        max_in_flight=active,
        imu_window_ns=10,
    )


class CameraFrameTests(unittest.TestCase):
    def test_depth_must_use_the_rgb_image_dimensions(self) -> None:
        rgb = RgbImage(data=b"\x00" * 6, encoding="rgb8", width=2, height=1)
        depth = DepthImage(data=b"\x00" * 4, width=1, height=2, scale_m=0.001)
        with self.assertRaisesRegex(ValueError, "aligned"):
            CameraFrame(meta=meta("frame", 100), rgb=rgb, depth=depth)

    def test_rgb_and_depth_are_required(self) -> None:
        pair = frame(1, 100)
        with self.assertRaisesRegex(ValueError, "RGB and depth"):
            replace(pair, depth=cast(DepthImage, None))
        with self.assertRaisesRegex(ValueError, "RGB and depth"):
            replace(pair, rgb=cast(RgbImage, None))

    def test_calibration_reference_is_required(self) -> None:
        pair = frame(1, 100)
        for calibration_id in (None, "", " "):
            with self.subTest(calibration_id=calibration_id):
                with self.assertRaisesRegex(ValueError, "calibration"):
                    replace(
                        pair, meta=replace(pair.meta, calibration_id=calibration_id)
                    )

    def test_depth_bytes_must_match_the_pixel_count(self) -> None:
        depth = frame(1, 100).depth
        for data in (b"", b"\x00", b"\x00" * 4, bytearray(b"\x00\x00")):
            with self.subTest(data=data):
                with self.assertRaisesRegex(ValueError, "uint16"):
                    replace(depth, data=cast(bytes, data))

    def test_depth_scale_must_be_finite_and_positive(self) -> None:
        depth = frame(1, 100).depth
        for scale_m in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(scale_m=scale_m):
                with self.assertRaisesRegex(ValueError, "scale"):
                    replace(depth, scale_m=scale_m)

    def test_invalid_depth_pixels_are_preserved_for_the_distance_adapter(self) -> None:
        depth = DepthImage(data=b"\x00\x00", width=1, height=1, scale_m=0.001)
        pair = replace(frame(1, 100), depth=depth)
        self.assertEqual(pair.depth.data, b"\x00\x00")

    def test_rgb8_bytes_must_match_the_pixel_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "three-channel"):
            RgbImage(data=b"\x00", encoding="rgb8", width=1, height=1)


class InferenceInputBufferTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = TimePoint(clock_id="clock", ns=1000)

    def test_each_model_must_finish_and_duplicate_completion_is_rejected(self) -> None:
        b = buffer()
        b.append(
            SensorInputs(frames=(frame(1, 100),), imu_samples=(imu(1, 100),)), self.now
        )
        request = present(b.acquire())
        b.complete("one", request.sequence)
        self.assertEqual(b.snapshot().frame_sequences, (1,))
        with self.assertRaises(ValueError):
            b.complete("one", request.sequence)
        self.assertEqual(b.snapshot().frame_sequences, (1,))
        b.complete("two", request.sequence)
        self.assertEqual(b.snapshot().frame_sequences, ())

    def test_later_completion_cannot_free_an_earlier_in_flight_frame(self) -> None:
        b = buffer()
        b.append(
            SensorInputs(
                frames=(frame(1, 100), frame(2, 110)),
                imu_samples=(imu(1, 100), imu(2, 110)),
            ),
            self.now,
        )
        first, second = present(b.acquire()), present(b.acquire())
        b.complete("one", second.sequence)
        b.complete("two", second.sequence)
        self.assertEqual(b.snapshot().frame_sequences, (1, 2))
        self.assertEqual(dict(b.snapshot().released_through), {"one": 0, "two": 0})
        b.complete("one", first.sequence)
        self.assertEqual(b.snapshot().frame_sequences, (1, 2))
        b.complete("two", first.sequence)
        self.assertEqual(b.snapshot().frame_sequences, ())
        self.assertEqual(dict(b.snapshot().released_through), {"one": 2, "two": 2})

    def test_capacity_rejects_new_frames_without_evicting_active_inputs(self) -> None:
        b = buffer(max_frames=2, active=1)
        issues = b.append(
            SensorInputs(
                frames=(frame(1, 100), frame(2, 110), frame(3, 120)),
                imu_samples=(imu(1, 100), imu(2, 110)),
            ),
            self.now,
        )
        self.assertEqual(len(issues), 1)
        first = present(b.acquire())
        self.assertIsNone(b.acquire())
        self.assertEqual(b.snapshot().frame_sequences, (1, 2))
        b.complete("one", first.sequence)
        b.complete("two", first.sequence)
        self.assertEqual(present(b.acquire()).sequence, 2)

    def test_imu_window_excludes_older_samples_and_samples_after_the_frame(
        self,
    ) -> None:
        b = buffer()
        b.append(
            SensorInputs(
                frames=(frame(1, 100),),
                imu_samples=(imu(1, 80), imu(2, 95), imu(3, 100), imu(4, 105)),
            ),
            self.now,
        )
        request = present(b.acquire())
        self.assertEqual(
            [s.meta.record_id for s in request.imu_samples], ["imu-2", "imu-3"]
        )

    def test_waits_for_imu_and_ignores_duplicate_input_batches(self) -> None:
        b = buffer()
        frames = SensorInputs(frames=(frame(1, 100),))
        b.append(frames, self.now)
        b.append(frames, self.now)
        self.assertIsNone(b.acquire())
        b.append(SensorInputs(imu_samples=(imu(1, 100),)), self.now)
        self.assertEqual(b.snapshot().frame_sequences, (1,))
        request = present(b.acquire())
        for model_id in ("one", "two"):
            b.complete(model_id, request.sequence)
        b.append(frames, self.now)
        self.assertIsNone(b.acquire())

    def test_imu_history_is_bounded_even_without_camera_frames(self) -> None:
        b = buffer(max_imu=2)
        b.append(
            SensorInputs(imu_samples=tuple(imu(i, i) for i in range(1, 6))), self.now
        )
        self.assertEqual(b.snapshot().imu_count, 2)
        self.assertEqual(present(b.latest_imu()).meta.record_id, "imu-5")

    def test_imu_gap_discards_unrecoverable_head_and_releases_sequence_gap(
        self,
    ) -> None:
        b = buffer()
        b.append(SensorInputs(frames=(frame(1, 100),)), self.now)
        self.assertIsNone(b.acquire())

        issues = b.append(
            SensorInputs(frames=(frame(2, 200),), imu_samples=(imu(1, 200),)),
            self.now,
        )
        self.assertEqual([i.code for i in issues], ["frame_discarded_no_imu"])
        self.assertIn("frame-1", issues[0].detail)
        self.assertEqual(b.snapshot().frame_sequences, (2,))
        self.assertEqual(dict(b.snapshot().released_through), {"one": 1, "two": 1})
        request = present(b.acquire())
        self.assertEqual(request.sequence, 2)
        self.assertEqual(request.imu_samples, (imu(1, 200),))
        for model_id in b.model_ids:
            b.complete(model_id, request.sequence)
        self.assertEqual(b.snapshot().frame_sequences, ())
        self.assertEqual(dict(b.snapshot().released_through), {"one": 2, "two": 2})

    def test_waits_for_delayed_imu_until_its_stream_passes_the_frame(self) -> None:
        b = buffer()
        issues = b.append(
            SensorInputs(frames=(frame(1, 100),), imu_samples=(imu(1, 89),)),
            self.now,
        )
        self.assertEqual(issues, ())
        self.assertIsNone(b.acquire())
        self.assertEqual(b.snapshot().frame_sequences, (1,))
        issues = b.append(SensorInputs(imu_samples=(imu(2, 90),)), self.now)
        self.assertEqual(issues, ())
        self.assertEqual(present(b.acquire()).sequence, 1)

    def test_rejected_imu_does_not_make_waiting_frame_unrecoverable(self) -> None:
        b = buffer()
        b.append(SensorInputs(frames=(frame(1, 100),)), self.now)
        bad = replace(imu(1, 200), meta=replace(meta("bad", 200), session_id="foreign"))
        issues = b.append(SensorInputs(imu_samples=(bad,)), self.now)
        self.assertEqual([i.code for i in issues], ["input_buffer_rejected"])
        self.assertEqual(b.snapshot().frame_sequences, (1,))
        b.append(SensorInputs(imu_samples=(imu(2, 100),)), self.now)
        self.assertEqual(present(b.acquire()).sequence, 1)

    def test_later_imu_preserves_older_frames_with_a_matching_sample(self) -> None:
        b = buffer()
        issues = b.append(
            SensorInputs(
                frames=(frame(1, 100), frame(2, 200)),
                imu_samples=(imu(1, 100), imu(2, 200)),
            ),
            self.now,
        )
        self.assertEqual(issues, ())
        first, second = present(b.acquire()), present(b.acquire())
        self.assertEqual(first.sequence, 1)
        self.assertEqual(first.imu_samples, (imu(1, 100),))
        self.assertEqual(second.sequence, 2)

    def test_discard_does_not_release_earlier_active_input_or_block_later_input(
        self,
    ) -> None:
        b = buffer()
        b.append(
            SensorInputs(frames=(frame(1, 100),), imu_samples=(imu(1, 100),)), self.now
        )
        first = present(b.acquire())
        b.complete("one", first.sequence)
        b.append(SensorInputs(frames=(frame(2, 200),)), self.now)
        issues = b.append(
            SensorInputs(frames=(frame(3, 300),), imu_samples=(imu(2, 300),)),
            self.now,
        )
        self.assertEqual([i.code for i in issues], ["frame_discarded_no_imu"])
        self.assertEqual(b.snapshot().frame_sequences, (1, 2, 3))
        self.assertEqual(dict(b.snapshot().released_through), {"one": 2, "two": 0})
        self.assertEqual(first.imu_samples, (imu(1, 100),))
        self.assertEqual(b.append(SensorInputs(), self.now), ())
        third = present(b.acquire())
        self.assertEqual(third.sequence, 3)
        for model_id in b.model_ids:
            b.complete(model_id, third.sequence)
        self.assertEqual(b.snapshot().active_sequences, (1,))
        self.assertEqual(b.snapshot().frame_sequences, (1, 2, 3))
        with self.assertRaises(ValueError):
            b.complete("one", 2)
        b.complete("two", first.sequence)
        self.assertEqual(b.snapshot().frame_sequences, ())
        self.assertEqual(dict(b.snapshot().released_through), {"one": 3, "two": 3})

    def test_full_buffer_recovers_after_imu_resumes(self) -> None:
        b = buffer(max_frames=2)
        b.append(SensorInputs(frames=(frame(1, 100), frame(2, 110))), self.now)
        issues = b.append(
            SensorInputs(frames=(frame(3, 200),), imu_samples=(imu(1, 200),)),
            self.now,
        )
        self.assertEqual([i.code for i in issues].count("frame_discarded_no_imu"), 2)
        self.assertEqual(b.snapshot().frame_sequences, ())
        b.append(
            SensorInputs(frames=(frame(4, 210),), imu_samples=(imu(2, 210),)),
            self.now,
        )
        request = present(b.acquire())
        self.assertEqual(request.frame.meta.record_id, "frame-4")
        for model_id in b.model_ids:
            b.complete(model_id, request.sequence)
        self.assertEqual(b.snapshot().frame_sequences, ())
        self.assertEqual(
            dict(b.snapshot().released_through),
            {"one": request.sequence, "two": request.sequence},
        )

    def test_recovery_keeps_frame_and_imu_storage_bounded_over_100_cycles(self) -> None:
        b = buffer(max_imu=2)
        b.append(SensorInputs(frames=(frame(1, 100),)), self.now)
        for sequence in range(2, 102):
            at = sequence * 100
            now = replace(self.now, ns=at)
            b.append(
                SensorInputs(
                    frames=(frame(sequence, at),), imu_samples=(imu(sequence, at),)
                ),
                now,
            )
            request = present(b.acquire())
            self.assertEqual(request.sequence, sequence)
            for model_id in b.model_ids:
                b.complete(model_id, request.sequence)
            self.assertEqual(b.snapshot().frame_sequences, ())
            self.assertLessEqual(b.snapshot().imu_count, b.max_imu_samples)
        self.assertEqual(dict(b.snapshot().released_through), {"one": 101, "two": 101})

    def test_foreign_session_unmapped_clock_future_and_old_inputs_are_rejected(
        self,
    ) -> None:
        for bad in (
            replace(meta("bad", 110), session_id="foreign"),
            replace(meta("bad", 110), aligned_at=TimePoint(clock_id="foreign", ns=110)),
            meta("bad", self.now.ns + 1),
            meta("bad", 99),
        ):
            with self.subTest(meta=bad):
                b = buffer()
                b.append(SensorInputs(frames=(frame(1, 100),)), self.now)
                issues = b.append(
                    SensorInputs(frames=(replace(frame(2, 110), meta=bad),)),
                    self.now,
                )
                self.assertEqual(len(issues), 1)
                self.assertEqual(b.snapshot().frame_sequences, (1,))

    def test_shared_frame_is_immutable(self) -> None:
        f = frame(1, 100)
        for obj, name, value in (
            (f, "rgb", f.rgb),
            (f.rgb, "data", b"changed"),
            (f.depth, "data", b"changed"),
        ):
            with self.subTest(component=type(obj).__name__):
                with self.assertRaises(FrozenInstanceError):
                    obj.__setattr__(name, value)

    def test_imu_capacity_does_not_evict_inputs_needed_by_an_active_model(self) -> None:
        b = buffer(max_imu=1)
        original = imu(1, 100)
        b.append(
            SensorInputs(frames=(frame(1, 100),), imu_samples=(original,)), self.now
        )
        request = present(b.acquire())
        issues = b.append(SensorInputs(imu_samples=(imu(2, 105),)), self.now)
        self.assertEqual(len(issues), 1)
        self.assertIs(present(b.latest_imu()), original)
        self.assertEqual(request.imu_samples, (original,))


class InputPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = ManualClock(TimePoint(clock_id="test-clock", ns=2_000_000_000))
        self.sources = ReplayObservations(synthetic_observations(self.clock.now()))
        self.camera = SyntheticCamera(self.clock, "test-session")
        self.imu = SyntheticImu(self.clock, "test-session")
        self.models = injected_models(self.sources)
        self.store = DrivingStateStore("test-session")
        self.evidence = MemoryEvidence()
        self.buffer = InferenceInputBuffer(
            session_id="test-session",
            clock_id="test-clock",
            model_ids=tuple(self.models),
            max_frames=4,
            max_imu_samples=32,
            max_in_flight=2,
            imu_window_ns=100_000_000,
        )
        self.collector = CollectHardwareService(
            state_store=self.store,
            inference_input_buffer=self.buffer,
            app_clock=self.clock,
            camera_reader=self.camera,
            imu_reader=self.imu,
            vehicle_speed_reader=self.sources,
            evidence_recorder=self.evidence,
        )
        self.inferencer = InferModelsService(
            store=self.store,
            inference_input_buffer=self.buffer,
            clock=self.clock,
            models=self.models,
            evidence=self.evidence,
        )

    def test_acquisition_only_updates_hardware_and_never_calls_a_model(self) -> None:
        previous = self.store.snapshot()
        state = self.collector.collect()
        self.assertIs(state.perception, previous.perception)
        self.assertEqual(state.hardware.speed, self.sources.current.speed)
        self.assertIsNotNone(state.hardware.latest_imu)
        self.assertTrue(all(not m.calls for m in self.models.values()))
        self.assertEqual(self.buffer.snapshot().frame_sequences, (1,))

    def test_camera_failure_still_collects_imu_and_speed(self) -> None:
        class FailingCamera:
            def read_frames(self) -> tuple[CameraFrame, ...]:
                raise OSError("camera disconnected")

        self.collector.camera_reader = FailingCamera()
        state = self.collector.collect()
        self.assertIsNotNone(state.hardware.latest_imu)
        self.assertEqual(state.hardware.speed, self.sources.current.speed)
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())
        self.assertTrue(
            any(
                issue.code == "collection_failed" and "camera:" in issue.detail
                for issue in state.hardware.issues
            )
        )
        self.assertEqual(self.evidence.records[-1].issues, state.hardware.issues)

    def test_rgb_without_depth_is_rejected_before_buffering(self) -> None:
        rgb = frame(1, 100).rgb

        class RgbOnlyCamera:
            def read_frames(self) -> tuple[CameraFrame, ...]:
                return (cast(CameraFrame, rgb),)

        self.collector.camera_reader = RgbOnlyCamera()
        state = self.collector.collect()
        self.inferencer.infer()
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())
        self.assertIsNotNone(state.hardware.latest_imu)
        self.assertEqual(state.hardware.speed, self.sources.current.speed)
        self.assertTrue(all(not model.calls for model in self.models.values()))
        self.assertTrue(
            any(
                issue.code == "collection_failed" and "camera:" in issue.detail
                for issue in state.hardware.issues
            )
        )

    def test_imu_failure_keeps_camera_frames_until_imu_recovers(self) -> None:
        class FailingImu:
            def read_samples(self) -> tuple[ImuSample, ...]:
                raise OSError("IMU disconnected")

        self.collector.imu_reader = FailingImu()
        state = self.collector.collect()
        self.assertIsNone(state.hardware.latest_imu)
        self.assertEqual(state.hardware.speed, self.sources.current.speed)
        self.assertEqual(self.buffer.snapshot().frame_sequences, (1,))
        self.assertTrue(
            any(
                issue.code == "collection_failed" and "imu:" in issue.detail
                for issue in state.hardware.issues
            )
        )
        self.inferencer.infer()
        self.assertTrue(all(not model.calls for model in self.models.values()))

        self.collector.imu_reader = self.imu
        self.collector.collect()
        self.inferencer.infer()
        self.assertTrue(
            all(model.calls[-1].sequence == 1 for model in self.models.values())
        )

    def test_no_new_camera_frames_still_collects_imu(self) -> None:
        class EmptyCamera:
            def read_frames(self) -> tuple[CameraFrame, ...]:
                return ()

        self.collector.camera_reader = EmptyCamera()
        state = self.collector.collect()
        self.assertIsNotNone(state.hardware.latest_imu)
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())
        self.assertEqual(state.hardware.issues, ())

    def test_imu_recovery_runs_both_models_and_records_the_discard(self) -> None:
        class EmptyImu:
            def read_samples(self) -> tuple[ImuSample, ...]:
                return ()

        self.collector.imu_reader = EmptyImu()
        self.collector.collect()
        self.inferencer.infer()
        self.clock.advance(200_000_000)
        self.collector.imu_reader = self.imu
        state = self.collector.collect()
        dropped = [
            i for i in state.hardware.issues if i.code == "frame_discarded_no_imu"
        ]
        self.assertEqual(len(dropped), 1)
        self.assertEqual(self.evidence.records[-1].issues, state.hardware.issues)
        self.assertEqual(self.evidence.records[-1].operation, "collect")
        state = self.inferencer.infer()
        one, two = (self.models[name].calls[-1] for name in ("model-1", "model-2"))
        self.assertIs(one, two)
        self.assertEqual(one.sequence, 2)
        self.assertEqual(one.imu_samples[-1].meta.aligned_at, one.frame.meta.aligned_at)
        self.assertEqual(state.perception.issues, ())
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())

    def test_imu_recovery_without_camera_input_retires_the_unusable_frame(self) -> None:
        class EmptySensors:
            def read_samples(self) -> tuple[ImuSample, ...]:
                return ()

            def read_frames(self) -> tuple[CameraFrame, ...]:
                return ()

        self.collector.imu_reader = EmptySensors()
        self.collector.collect()
        self.collector.imu_reader = self.imu
        self.collector.camera_reader = EmptySensors()
        self.clock.advance(200_000_000)
        state = self.collector.collect()
        self.assertIn("frame_discarded_no_imu", {i.code for i in state.hardware.issues})
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())
        self.inferencer.infer()
        self.assertTrue(all(not model.calls for model in self.models.values()))
        self.collector.camera_reader = self.camera
        self.clock.advance(50_000_000)
        self.collector.collect()
        self.inferencer.infer()
        self.assertTrue(
            all(model.calls[-1].sequence == 2 for model in self.models.values())
        )

    def test_collection_recovers_from_a_buffer_filled_during_imu_outage(self) -> None:
        class EmptyImu:
            def read_samples(self) -> tuple[ImuSample, ...]:
                return ()

        self.collector.imu_reader = EmptyImu()
        for _ in range(self.buffer.max_frames):
            self.collector.collect()
            self.inferencer.infer()
            self.clock.advance(200_000_000)
        self.collector.imu_reader = self.imu
        state = self.collector.collect()
        self.assertEqual(
            [i.code for i in state.hardware.issues].count("frame_discarded_no_imu"),
            self.buffer.max_frames,
        )
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())
        self.inferencer.infer()
        self.clock.advance(200_000_000)
        self.collector.collect()
        self.inferencer.infer()
        self.assertTrue(all(len(model.calls) == 1 for model in self.models.values()))
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())

    def test_no_new_imu_samples_still_collects_camera_frames(self) -> None:
        class EmptyImu:
            def read_samples(self) -> tuple[ImuSample, ...]:
                return ()

        self.collector.imu_reader = EmptyImu()
        state = self.collector.collect()
        self.assertIsNone(state.hardware.latest_imu)
        self.assertEqual(self.buffer.snapshot().frame_sequences, (1,))
        self.assertEqual(state.hardware.issues, ())

    def test_both_models_receive_the_same_input_and_do_not_overwrite_hardware(
        self,
    ) -> None:
        hardware = self.collector.collect().hardware
        state = self.inferencer.infer()
        one, two = (self.models[name].calls[-1] for name in ("model-1", "model-2"))
        self.assertIs(one, two)
        self.assertIs(one.frame, two.frame)
        self.assertIs(one.frame.rgb, two.frame.rgb)
        self.assertIs(one.frame.depth, two.frame.depth)
        self.assertEqual(one.frame.depth.scale_m, 0.001)
        self.assertEqual(one.frame.meta.calibration_id, "synthetic-camera-v1")
        self.assertEqual(len(state.perception.results), 2)
        self.assertIs(state.hardware, hardware)
        self.assertNotIn("CameraFrame", repr(state))
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())

    def test_no_new_input_does_not_call_models_or_republish_state(self) -> None:
        before = self.store.snapshot()
        self.assertIs(self.inferencer.infer(), before)
        self.assertEqual(self.evidence.records, [])

    def test_raw_input_changes_do_not_invalidate_unchanged_decision_inputs(
        self,
    ) -> None:
        self.collector.collect()
        before = self.inferencer.infer()
        self.clock.advance(1)
        after = self.collector.collect()
        self.assertIs(after.perception, before.perception)
        self.assertGreater(after.hardware.version, before.hardware.version)
        self.assertEqual(after.observation_version, before.observation_version)

    def test_concurrent_collection_calls_do_not_overlap_sensor_reads(self) -> None:
        entered, overlap, release = Event(), Event(), Event()
        guard = Lock()
        active = 0

        class BlockingCamera(SyntheticCamera):
            def read_frames(self) -> tuple[CameraFrame, ...]:
                nonlocal active
                with guard:
                    active += 1
                    if active > 1:
                        overlap.set()
                entered.set()
                try:
                    if not release.wait(3):
                        raise TimeoutError("test camera was not released")
                    return super().read_frames()
                finally:
                    with guard:
                        active -= 1

        self.collector.camera_reader = BlockingCamera(self.clock, "test-session")
        start = Barrier(3)

        def collect() -> None:
            start.wait(timeout=3)
            self.collector.collect()

        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(collect) for _ in range(2)]
            try:
                start.wait(timeout=3)
                self.assertTrue(entered.wait(1))
                self.assertFalse(overlap.wait(0.1))
            finally:
                release.set()
            for call in calls:
                call.result(timeout=1)

        self.assertFalse(overlap.is_set())
        self.assertEqual(self.buffer.snapshot().frame_sequences, (1, 2))
        self.assertFalse(self.store.snapshot().hardware.issues)

    def test_collection_continues_while_model_execution_is_blocked(self) -> None:
        entered, release = Event(), Event()

        def block(model_input: ModelInput) -> None:
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test model was not released")

        self.models["model-1"].on_infer = block
        self.collector.collect()
        with ThreadPoolExecutor(max_workers=2) as pool:
            running = pool.submit(self.inferencer.infer)
            try:
                self.assertTrue(entered.wait(1))
                speed = present(self.sources.current.speed)
                self.sources.current = replace(
                    self.sources.current, speed=replace(speed, value=12.0)
                )
                hardware = (
                    pool.submit(self.collector.collect).result(timeout=1).hardware
                )
                self.assertEqual(present(hardware.speed).value, 12.0)
                self.assertEqual(self.buffer.snapshot().frame_sequences, (1, 2))
            finally:
                release.set()
            result = running.result(timeout=1)
        self.assertIs(result.hardware, hardware)
        self.assertEqual(present(result.hardware.speed).value, 12.0)
        self.assertEqual(self.buffer.snapshot().frame_sequences, (2,))

    def test_full_frame_buffer_does_not_prevent_speed_updates(self) -> None:
        for _ in range(self.buffer.max_frames):
            self.collector.collect()
        before = self.buffer.snapshot().frame_sequences
        speed = present(self.sources.current.speed)
        self.sources.current = replace(
            self.sources.current, speed=replace(speed, value=12.0)
        )
        state = self.collector.collect()
        self.assertEqual(present(state.hardware.speed).value, 12.0)
        self.assertEqual(self.buffer.snapshot().frame_sequences, before)
        self.assertIn("input_buffer_rejected", {i.code for i in state.hardware.issues})

    def test_collection_and_storage_failures_are_recorded_together(self) -> None:
        class FailingImu:
            def read_samples(self) -> tuple[ImuSample, ...]:
                raise OSError("IMU disconnected")

        for _ in range(self.buffer.max_frames):
            self.collector.collect()
        self.collector.imu_reader = FailingImu()
        state = self.collector.collect()

        self.assertEqual(
            {issue.code for issue in state.hardware.issues},
            {"collection_failed", "input_buffer_rejected"},
        )
        self.assertEqual(self.evidence.records[-1].issues, state.hardware.issues)
        self.assertEqual(self.evidence.records[-1].snapshot, state)

    def test_collection_returns_the_state_after_recording_failure(self) -> None:
        self.evidence.fail = True
        state = self.collector.collect()
        self.assertIs(state, self.store.snapshot())
        self.assertEqual(present(state.recording_issue).code, "recording_failed")
        self.assertFalse(state.hardware.issues)
        self.assertEqual(self.buffer.snapshot().frame_sequences, (1,))

    def test_wrong_frame_result_is_rejected_and_other_model_still_runs(self) -> None:
        class WrongFrame(InjectedModel):
            def infer(self, model_input: ModelInput) -> ModelResult:
                return replace(super().infer(model_input), frame_id="another-frame")

        self.inferencer.models["model-1"] = WrongFrame(
            "model-1", PerceptionObservations
        )
        self.collector.collect()
        result = self.inferencer.infer()
        self.assertIn("model_failed", {i.code for i in result.perception.issues})
        self.assertEqual(len(self.models["model-2"].calls), 1)
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())

    def test_conflicting_model_observations_are_not_selected_arbitrarily(self) -> None:
        signal = present(self.sources.current.signal)
        conflicting = replace(
            signal, value=replace(present(signal.value), color=SignalColor.RED)
        )
        self.models["model-2"].observations = lambda: PerceptionObservations(
            signal=conflicting
        )
        self.collector.collect()
        result = self.inferencer.infer()
        self.assertIsNone(result.perception.observations.signal)
        self.assertIn(
            "model_observation_conflict", {i.code for i in result.perception.issues}
        )

    def test_superseded_inference_is_recorded_without_replacing_newer_state(
        self,
    ) -> None:
        latest = PerceptionObservations(signal=self.sources.current.signal)

        def publish_newer(model_input: ModelInput) -> None:
            self.store.publish_perception(
                latest, (), model_input.sequence + 1, self.clock.now(), ()
            )

        self.models["model-1"].on_infer = publish_newer
        self.collector.collect()
        state = self.inferencer.infer()

        self.assertEqual(state.perception.input_sequence, 2)
        self.assertEqual(state.perception.observations, latest)
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())
        record = self.evidence.records[-1]
        self.assertEqual(record.operation, "infer")
        self.assertEqual(record.snapshot, state)
        self.assertIn("superseded_inference", {issue.code for issue in record.issues})

    def test_inference_returns_the_state_after_recording_failure(self) -> None:
        self.collector.collect()
        self.evidence.fail = True
        state = self.inferencer.infer()

        self.assertIs(state, self.store.snapshot())
        self.assertEqual(state.perception.input_sequence, 1)
        self.assertEqual(len(state.perception.results), 2)
        self.assertEqual(present(state.recording_issue).code, "recording_failed")
        self.assertEqual(self.buffer.snapshot().frame_sequences, ())

    def test_old_model_publication_cannot_replace_newer_results(self) -> None:
        latest = PerceptionObservations(signal=self.sources.current.signal)
        self.assertTrue(
            self.store.publish_perception(latest, (), 2, self.clock.now(), ())
        )
        before = self.store.snapshot()
        self.assertFalse(
            self.store.publish_perception(
                PerceptionObservations(),
                (),
                1,
                self.clock.now(),
                (),
            )
        )
        self.assertIs(self.store.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
