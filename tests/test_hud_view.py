import os
import unittest
from contextlib import ExitStack
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from unittest.mock import Mock, patch

from simulation_fixtures import ManualClock, SyntheticCamera, synthetic_observations

from dilemma_zone.adapter_factory import build_adapters
from dilemma_zone.adapters.inbound.gui.session import run_visual
from dilemma_zone.adapters.outbound.model_inference.stopline.onnx import StopLineResult
from dilemma_zone.adapters.outbound.model_inference.traffic.onnx import (
    SignalDetection,
    TrafficResult,
)
from dilemma_zone.adapters.outbound.view.port import HudDisplayPort
from dilemma_zone.application.driving_state import (
    DecisionDiagnostics,
    DilemmaZoneDecision,
    DrivingState,
    PerceptionState,
)
from dilemma_zone.application.observation_validation import ObservationValidator
from dilemma_zone.application.ports.common.dto import (
    Issue,
    MotionObservations,
    Observation,
    SignalColor,
)
from dilemma_zone.application.ports.inbound import ReadDrivingStatePort
from dilemma_zone.application.ports.model_inference.dto import PerceptionObservations
from dilemma_zone.application.ports.speed.dto import CenterFrameSpeed
from dilemma_zone.application.state_store import DrivingStateStore
from dilemma_zone.bootstrap import build_application
from dilemma_zone.domain.values import Judgement, NotificationIntent
from dilemma_zone.settings import ViewMode, ViewSettings, read_settings

CONFIG = Path(__file__).parent / "fixtures/simulation.toml"
HAS_DRAWING = all(find_spec(name) for name in ("cv2", "numpy"))


class ViewConfigurationTests(unittest.TestCase):
    def test_modes_and_monitor_selection(self) -> None:
        self.assertEqual(read_settings(CONFIG).view.mode, ViewMode.NONE)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cfg.toml"
            for mode in ViewMode:
                path.write_text(
                    CONFIG.read_text()
                    + f'\n[view]\nmode = "{mode.value}"\ndisplay_index = 1\n'
                )
                self.assertEqual(
                    read_settings(path).view, ViewSettings(mode=mode, display_index=1)
                )
            for option in (
                'mode = "other"',
                "display_index = -1",
                "display_index = true",
            ):
                path.write_text(CONFIG.read_text() + "\n[view]\n" + option)
                with self.assertRaises(ValueError):
                    read_settings(path)

    def test_sync_paints_each_completed_snapshot_on_caller_thread(self) -> None:
        settings = read_settings(CONFIG)
        settings = replace(
            settings,
            adapters=replace(
                settings.adapters, output="simulation_fixtures:build_output"
            ),
        )
        main_thread = get_ident()
        observed: list[int] = []
        with ExitStack() as resources:
            adapters = build_adapters(settings, resources=resources)
            app = build_application(adapters, settings)
            state_reader = Mock(spec=ReadDrivingStatePort, wraps=app.store)

            def render(state: DrivingState) -> None:
                self.assertEqual(get_ident(), main_thread)
                self.assertEqual(len(state.frame_results), 2)
                if not observed or observed[-1] != state.frame_sequence:
                    observed.append(state.frame_sequence)

            display = Mock(spec=HudDisplayPort)
            display.render.side_effect = render
            result = run_visual(
                app.runtime,
                state_reader=state_reader,
                display=display,
                poll=lambda: True,
                probe=lambda _: None,
                frame_count=3,
                fps=120,
                sync=True,
            )
            self.assertEqual(result, 3)
            self.assertEqual(observed, [1, 2, 3])
            self.assertEqual(state_reader.snapshot.call_count, 3)

            # Closing before the first paint must release a synchronous producer.
            count = run_visual(
                app.runtime,
                state_reader=state_reader,
                display=display,
                poll=lambda: False,
                probe=lambda _: None,
                frame_count=None,
                fps=30,
                sync=True,
            )
            self.assertLessEqual(count, 1)


@unittest.skipUnless(HAS_DRAWING, "requires hud drawing dependencies")
class HudComponentsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = read_settings(CONFIG)
        self.clock = ManualClock(self.settings.clock)
        frame = SyntheticCamera(self.clock, self.settings.session_id).read_frames()[0]
        self.frame = replace(frame, rgb=replace(frame.rgb, data=bytes(12)))
        self.state = DrivingState(
            session_id=frame.meta.session_id, latest_frame=self.frame, frame_sequence=99
        )
        self.validator = ObservationValidator(self.settings.validation)

    def test_model_input_outlines_are_visible_before_inference(self) -> None:
        from unittest.mock import Mock

        from dilemma_zone.adapters.outbound.view.hud import (
            INPUT_REGIONS,
            StatusPanel,
            draw_hud,
        )

        traffic = Mock()
        traffic.input_region.return_value = (240, 104, 1200, 520)
        stopline = Mock()
        stopline.input_region.return_value = (240, 402, 1200, 810)
        rgb = replace(self.frame.rgb, width=1440, height=810, data=bytes(1440 * 810 * 3))
        depth = replace(self.frame.depth, width=1440, height=810, data=bytes(1440 * 810 * 2))
        state = replace(self.state, latest_frame=replace(self.frame, rgb=rgb, depth=depth))
        status = StatusPanel.read(state, self.clock.now(), self.validator)
        models = (("traffic", traffic), ("stopline", stopline))
        image = draw_hud(state, status, models)
        traffic.input_region.assert_called_once_with(1440, 810)
        stopline.input_region.assert_called_once_with(1440, 810)
        self.assertEqual(tuple(image[92, 600]), INPUT_REGIONS["traffic"][1])
        self.assertEqual(tuple(image[357, 600]), INPUT_REGIONS["stopline"][1])
        self.assertEqual(tuple(image[719, 600]), INPUT_REGIONS["stopline"][1])
        self.assertEqual(tuple(image[250, 600]), (0, 0, 0))
        traffic.input_region.side_effect = ValueError("crop exceeds frame")
        image = draw_hud(state, status, models)
        self.assertEqual(tuple(image[92, 600]), (0, 0, 0))
        self.assertEqual(tuple(image[357, 600]), INPUT_REGIONS["stopline"][1])

    def test_draws_only_matching_regions_preserves_rgb_and_demo_palette(self) -> None:
        from dilemma_zone.adapters.outbound.view.hud import (
            CROSSWALK,
            RED,
            STOPLINE,
            StatusPanel,
            draw_hud,
        )

        np = import_module("numpy")
        at = self.clock.now()
        obs = PerceptionObservations()
        mask = StopLineResult(
            model_id="stopline",
            model_version="test",
            input_sequence=1,
            frame_id=self.frame.meta.record_id,
            input_at=at,
            observations=obs,
            width=2,
            height=2,
            mask=bytes((1, 2, 0, 0)),
        )
        boxes = TrafficResult(
            model_id="traffic",
            model_version="test",
            input_sequence=1,
            frame_id=mask.frame_id,
            input_at=at,
            observations=obs,
            detections=(
                SignalDetection(
                    label="red", score=0.95, box_xyxy=(0.25, 1.25, 1, 1.75)
                ),
            ),
        )
        state = replace(
            self.state,
            perception=PerceptionState(results=(mask, boxes), input_sequence=1),
        )
        panel = StatusPanel.read(state, at, self.validator)
        image = draw_hud(state, panel)
        self.assertEqual(image.shape, (720, 1280, 3))
        for x, color in ((10, STOPLINE), (800, CROSSWALK)):
            self.assertEqual(tuple(image[200, x]), tuple(int(c * 0.6) for c in color))
        self.assertEqual(tuple(image[450, 300]), RED)
        self.assertEqual(self.frame.rgb.data, bytes(12))
        stale = replace(
            state,
            latest_frame=replace(
                self.frame, meta=replace(self.frame.meta, record_id="new")
            ),
        )
        clean = draw_hud(stale, panel)
        self.assertFalse(np.any(clean[200, 10]))
        self.assertFalse(np.any(clean[450, 300]))

    def test_late_batch_holds_each_overlay_until_its_next_result(self) -> None:
        from dilemma_zone.adapters.outbound.view import hud

        store = DrivingStateStore(self.state.session_id)
        old = self.frame
        store.publish_frame(old)
        at = self.clock.now()
        self.clock.advance(100_000_000)
        now = self.clock.now()
        current = replace(old, meta=replace(
            old.meta, record_id="frame-2", source_at=now, aligned_at=now, received_at=now
        ))
        store.publish_frame(current)
        observations = PerceptionObservations()
        signal = TrafficResult(
            model_id="traffic", model_version="v1", input_sequence=1, frame_id=old.meta.record_id,
            input_at=at, observations=observations,
            detections=(SignalDetection(label="red", score=0.9, box_xyxy=(0.25, 1.25, 1, 1.75)),),
        )
        mask = StopLineResult(
            model_id="stopline", model_version="v1", input_sequence=1, frame_id=old.meta.record_id,
            input_at=at, observations=observations, width=2, height=2, mask=bytes([1, 0, 0, 0]),
        )
        store.publish_perception(observations, (signal, mask), 1, (), input_frame=old)
        panel = hud.StatusPanel.read(store.snapshot(), now, self.validator)
        with patch.object(hud, "label", wraps=hud.label) as labels:
            image = hud.draw_hud(store.snapshot(), panel)
        self.assertIn("HELD   Traffic 100 ms  /  Stop line 100 ms", [c.args[1] for c in labels.call_args_list])
        self.assertEqual(tuple(image[450, 300]), hud.RED)
        self.assertTrue(image[200, 10].any())
        self.assertEqual(store.snapshot().frame_results, ())
        empty = replace(signal, input_sequence=2, frame_id=current.meta.record_id, input_at=now, detections=())
        failure = Issue(code="model_failed", detail="stopline")
        store.publish_perception(observations, (empty,), 2, (failure,), input_frame=current)
        state = store.snapshot()
        self.assertEqual(state.perception.results, (empty,))
        with patch.object(hud, "label", wraps=hud.label) as labels:
            image = hud.draw_hud(state, panel)
        self.assertIn("HELD   Stop line 100 ms", [c.args[1] for c in labels.call_args_list])
        self.assertFalse(image[450, 300].any())
        self.assertTrue(image[200, 10].any())
        changed = replace(current, meta=replace(current.meta, calibration_id="other-camera"))
        image = hud.draw_hud(store.publish_frame(changed), panel)
        self.assertFalse(image[200, 10].any())

    def test_hud_shows_observed_color_only_on_selected_box_and_preserves_raw_detections(self) -> None:
        from dilemma_zone.adapters.outbound.view import hud

        now = self.clock.now()
        signal = synthetic_observations(now).signal
        signal = replace(signal, meta=replace(signal.meta, confidence=0.65))
        raw = SignalDetection(label="green", score=0.91, box_xyxy=(0, 0, 1, 1))
        target = replace(raw, box_xyxy=(1, 1, 2, 2))
        result = TrafficResult(
            model_id="traffic", model_version="test", input_sequence=1,
            frame_id=self.frame.meta.record_id, input_at=now,
            observations=PerceptionObservations(signal=signal), detections=(raw, target), target_index=1,
        )
        state = replace(self.state, perception=PerceptionState(results=(result,)))
        with patch.object(hud, "draw_signals") as draw:
            hud.draw_hud(state, hud.StatusPanel.read(state, now, self.validator))
        self.assertEqual(draw.call_args.args[1], [raw, replace(target, label="yellow", score=0.65)])
        self.assertEqual(result.detections[1], target)

    def test_first_stop_or_go_is_held_for_five_seconds(self):
        for first in (Judgement.STOP, Judgement.GO):
            with self.subTest(first=first):
                self._check_first_yellow_hold(first)

    def _check_first_yellow_hold(self, first):
        from dilemma_zone.adapters.outbound.view.hud import StatusPanel, VERDICTS

        now = self.clock.now()
        obs = synthetic_observations(now, session_id=self.state.session_id)
        store = DrivingStateStore(self.state.session_id)
        store.publish_speed(obs.speed)
        perception = PerceptionObservations(direction=obs.direction, signal=obs.signal)
        store.publish_perception(perception, (), 1, ())

        def commit(judgement, event):
            at = self.clock.now()
            decision = DilemmaZoneDecision(
                observation_version=store.snapshot().observation_version,
                context=obs.context,
                yellow_event_id=event,
                decided_at=at,
                valid_until=replace(at, ns=at.ns + 10**9),
                judgement=judgement,
                notification=NotificationIntent.CLEAR,
                issues=(),
            )
            self.assertTrue(store.publish_decision(decision))

        def panel():
            return StatusPanel.read(store.snapshot(), self.clock.now(), self.validator)

        event = obs.signal.value.yellow_event_id
        commit(Judgement.NEITHER, event)
        self.assertFalse(store.snapshot().yellow_result.committed)
        self.assertEqual(VERDICTS[panel().judgement][0], "NEITHER")
        self.assertIsNone(store.snapshot().displayed_decision)
        expired = StatusPanel.read(
            store.snapshot(), replace(now, ns=now.ns + 10**9 + 1), self.validator
        )
        self.assertIsNone(expired.judgement)
        commit(Judgement.UNDETERMINED, event)
        self.assertIsNone(panel().judgement)
        commit(first, event)
        self.assertEqual(
            VERDICTS[panel().judgement][0],
            "STOP" if first == Judgement.STOP else "GO",
        )
        store.publish_speed(replace(obs.speed, value=8))
        self.assertIsNone(store.snapshot().current_decision(now))
        self.assertEqual(panel().judgement, first)
        commit(Judgement.UNDETERMINED, event)
        self.assertEqual(panel().judgement, first)
        commit(Judgement.NEITHER, event)
        self.assertEqual(
            store.snapshot().current_decision(now).judgement, Judgement.NEITHER
        )
        self.assertEqual(panel().judgement, first)
        red = replace(
            obs.signal,
            value=replace(
                obs.signal.value, color=SignalColor.RED, yellow_event_id=None
            ),
        )
        store.publish_perception(replace(perception, signal=red), (), 2, ())
        commit(Judgement.OUT_OF_SCOPE, None)
        self.clock.advance(2 * 10**9)
        self.assertEqual(panel().judgement, first)
        store.publish_speed(None)
        self.assertEqual(panel().judgement, first)
        store.publish_speed(
            replace(
                obs.speed,
                value=0,
                issues=(Issue(code="expired_input", detail="speed"),),
            )
        )
        self.assertEqual(panel().judgement, first)
        store.publish_speed(replace(obs.speed, value=0))
        self.assertEqual(store.snapshot().yellow_result.released, "stopped")
        store.publish_speed(obs.speed)
        self.assertEqual(panel().judgement, first)
        opposite = Judgement.GO if first == Judgement.STOP else Judgement.STOP
        commit(opposite, "next-yellow")
        self.clock.advance(2_999_999_999)
        self.assertEqual(panel().judgement, first)
        self.clock.advance(1)
        self.assertIsNone(panel().judgement)
        commit(opposite, event)
        self.assertIsNone(panel().judgement)
        commit(opposite, "next-yellow")
        self.assertEqual(panel().judgement, opposite)

    def test_yellow_result_resets_for_green_another_target_or_new_yellow(self):
        from dilemma_zone.application.driving_state import YellowResult

        obs = synthetic_observations(self.clock.now())
        signal = obs.signal.value
        saved = YellowResult(
            obs.context, signal.yellow_event_id, Judgement.NEITHER, self.clock.now()
        )
        red = saved.observe_signal(
            replace(signal, color=SignalColor.RED, yellow_event_id=None)
        )
        self.assertTrue(red.red_seen)
        self.assertIsNone(red.observe_signal(replace(signal, color=SignalColor.GREEN)))
        self.assertIsNone(red.observe_signal(replace(signal, signal_id="other")))
        self.assertIsNone(red.observe_signal(replace(signal, yellow_event_id="new")))

    def test_passage_without_a_yellow_decision_is_shown_in_hud(self):
        from dilemma_zone.application.driving_state import IntersectionPassage
        from dilemma_zone.adapters.outbound.view.hud import StatusPanel
        from dilemma_zone.application.ports.model_inference.dto import LightTracks

        at = self.clock.now()
        empty = frozenset()

        def tracks(ns, ids):
            return LightTracks(replace(at, ns=ns), frozenset(ids), frozenset(ids))

        crossing = IntersectionPassage()
        for ns in (0, 2_000_000_000):
            crossing = crossing.observe(tracks(ns, empty), fixed_group=False)
        self.assertFalse(crossing.passed)
        for ns, ids in ((3_000_000_000, [1]), (4_000_000_000, []), (5_000_000_000, [])):
            crossing = crossing.observe(tracks(ns, ids), fixed_group=False)
        state = replace(self.state, intersection=crossing)
        self.assertTrue(StatusPanel.read(state, at, self.validator).intersection_passed)
        self.assertFalse(
            crossing.observe(tracks(6_000_000_000, [2]), fixed_group=False).passed
        )

    def test_panel_uses_current_decision_and_expires_readings(self) -> None:
        from dilemma_zone.adapters.outbound.view.hud import StatusPanel

        now = self.clock.now()
        speed = Observation(value=10.0, meta=self.frame.meta)
        distance = replace(speed, value=23.0)
        state = replace(
            self.state,
            speed=speed,
            perception=PerceptionState(
                observations=PerceptionObservations(
                    motion=MotionObservations(distance=distance)
                )
            ),
            decision=DilemmaZoneDecision(
                observation_version=0,
                context=None,
                yellow_event_id=None,
                decided_at=now,
                valid_until=now,
                judgement=Judgement.GO,
                notification=NotificationIntent.CLEAR,
                issues=(),
            ),
        )
        state = replace(state, displayed_decision=state.decision)
        status = StatusPanel.read(state, now, self.validator)
        live = {row.name: row for row in status.live}
        self.assertEqual(status.judgement, Judgement.GO)
        from dilemma_zone.adapters.outbound.view import hud

        with patch.object(hud, "label", wraps=hud.label) as painted:
            status.draw(import_module("numpy").zeros((720, 1280, 3), dtype="uint8"))
        above = [
            c.args[1] for c in painted.call_args_list if c.args[2][1] < hud.LAST_TOP
        ]
        self.assertEqual(above, ["DECISION", "GO"])
        self.assertEqual([c.args[1] for c in painted.call_args_list].count("SPEED"), 1)
        self.assertEqual(
            (live["SPEED"].value, live["STOP DIST"].value), ("36.0 km/h", "23.0 m")
        )
        self.assertEqual(
            StatusPanel.read(
                replace(state, observation_version=1), now, self.validator
            ).judgement, Judgement.GO
        )
        self.clock.advance(max(self.settings.validation.max_age_ns, 5_000_000_000) + 1)
        expired = StatusPanel.read(state, self.clock.now(), self.validator)
        self.assertIsNone(expired.judgement)
        self.assertEqual(
            [row.status for row in expired.live if row.name in ("SPEED", "STOP DIST")],
            ["STALE", "STALE"],
        )
        self.assertEqual(expired.last, Judgement.GO)

    def test_last_decision_uses_frozen_values_while_live_inputs_recover(self) -> None:
        from dilemma_zone.adapters.outbound.view.hud import StatusPanel

        now = self.clock.now()
        obs = synthetic_observations(now, session_id=self.state.session_id)
        diag = DecisionDiagnostics(
            observations=replace(obs, motion=replace(obs.motion, distance=None)),
            validation=self.settings.validation,
            parameters=self.settings.parameters,
            calculation_inputs_checked=True,
            skew_ns=0,
        )
        decision = DilemmaZoneDecision(
            observation_version=1,
            context=obs.context,
            yellow_event_id="y1",
            decided_at=now,
            valid_until=replace(now, ns=now.ns + 1_000_000_000),
            judgement=Judgement.UNDETERMINED,
            notification=NotificationIntent.UNDETERMINED,
            issues=(Issue(code="missing_input", detail="distance"),),
            diagnostics=diag,
        )
        state = replace(
            self.state,
            speed=obs.speed,
            decision=decision,
            observation_version=2,
            perception=PerceptionState(
                observations=PerceptionObservations(
                    direction=obs.direction,
                    signal=obs.signal,
                    timing=obs.timing,
                    motion=obs.motion,
                )
            ),
        )
        status = StatusPanel.read(state, now, self.validator, expanded=True)
        live = {r.name: r for r in status.live}
        frozen = {r.name: r for r in status.historical}
        self.assertIsNone(status.judgement)
        self.assertEqual(status.last, Judgement.UNDETERMINED)
        self.assertEqual(
            (live["STOP DIST"].value, live["STOP DIST"].status), ("30.0 m", "OK")
        )
        self.assertEqual(frozen["STOP DIST"].status, "MISS")
        self.assertEqual(status.blockers, ("Stop distance: missing",))
        self.assertIsNone(status.can_stop)
        self.assertIsNone(status.can_pass)
        skipped = replace(
            state,
            decision=replace(
                decision,
                diagnostics=replace(
                    diag, calculation_inputs_checked=False, skew_ns=None
                ),
            ),
        )
        rows = StatusPanel.read(skipped, now, self.validator, expanded=True).historical
        self.assertEqual(
            next(r.status for r in rows if r.name == "ARRIVAL TIME"), "SKIP"
        )

    def test_live_table_reports_target_mismatch_optional_input_and_time_skew(
        self,
    ) -> None:
        from dilemma_zone.adapters.outbound.view.hud import StatusPanel

        now = self.clock.now()
        obs = synthetic_observations(now, session_id=self.state.session_id)
        assert obs.speed and obs.signal and obs.signal.value and obs.motion.distance
        old = replace(now, ns=now.ns - 800_000_000)
        state = replace(
            self.state,
            speed=replace(
                obs.speed, meta=replace(obs.speed.meta, source_at=old, aligned_at=old)
            ),
            perception=PerceptionState(
                observations=PerceptionObservations(
                    direction=obs.direction,
                    signal=replace(
                        obs.signal, value=replace(obs.signal.value, signal_id="other")
                    ),
                    timing=obs.timing,
                    motion=replace(
                        obs.motion,
                        acceleration=None,
                        distance=replace(
                            obs.motion.distance,
                            meta=replace(obs.motion.distance.meta, target_id="other"),
                        ),
                    ),
                )
            ),
        )
        rows = {r.name: r for r in StatusPanel.read(state, now, self.validator).live}
        self.assertEqual(rows["SPEED"].value, "36.0 km/h")
        self.assertEqual(rows["ACCEL"].status, "OPT")
        self.assertEqual(rows["STOP DIST"].status, "MISMATCH")
        self.assertEqual(rows["SIGNAL"].status, "MISMATCH")
        self.assertEqual(rows["TIME SKEW"].status, "FAIL")
        self.assertIn("0.80", rows["TIME SKEW"].value)
        assert state.speed
        model_speed = CenterFrameSpeed(
            value=state.speed.value, meta=state.speed.meta, lookahead_ns=3_000_000_000
        )
        model_rows = {
            r.name: r
            for r in StatusPanel.read(
                replace(state, speed=model_speed), now, self.validator
            ).live
        }
        self.assertEqual(
            (model_rows["TIME SKEW"].value, model_rows["TIME SKEW"].status),
            ("0.80 / 3.5 s", "OK"),
        )
        self.assertEqual(model_rows["SPEED"].age, "0.8s")
        self.assertEqual(model_rows["SIGNAL"].status, "MISMATCH")

    @unittest.skipUnless(find_spec("pygame"), "requires pygame-ce")
    def test_sync_hud_uses_the_displayed_frames_time_during_next_inference(
        self,
    ) -> None:
        from dilemma_zone.adapters.outbound.clock._replay import ReplayFrameClock
        from dilemma_zone.adapters.outbound.view.hud import StatusPanel
        from dilemma_zone.adapters.outbound.view.hud_display import open_display

        clock = ReplayFrameClock(self.state.session_id)
        first = clock.now()
        meta = replace(
            self.frame.meta,
            origin="replay",
            source_at=first,
            aligned_at=first,
            received_at=first,
        )
        displayed = replace(self.state, latest_frame=replace(self.frame, meta=meta))
        clock.advance_to(replace(first, ns=33_333_333))
        settings = replace(self.settings, view=ViewSettings(mode=ViewMode.WINDOW))
        with (
            patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}),
            open_display(settings, clock) as display,
            patch.object(StatusPanel, "read", wraps=StatusPanel.read) as read,
        ):
            display.render(displayed)
            self.assertEqual(read.call_args.args[1], first)

    @unittest.skipUnless(find_spec("pygame"), "requires pygame-ce")
    def test_same_frame_repaints_on_late_results_and_when_speed_expires(self) -> None:
        from dilemma_zone.adapters.outbound.view.hud import draw_hud
        from dilemma_zone.adapters.outbound.view.hud_display import open_display

        settings = replace(self.settings, view=ViewSettings(mode=ViewMode.WINDOW))
        state = replace(self.state, speed=Observation(value=10.0, meta=self.frame.meta))
        with (
            patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}),
            open_display(settings, self.clock) as display,
            patch(
                "dilemma_zone.adapters.outbound.view.hud_display.draw_hud", wraps=draw_hud
            ) as draw,
        ):
            display.render(state)
            display.render(state)
            self.assertEqual(draw.call_count, 1)
            state = replace(state, perception=PerceptionState(input_sequence=1))
            display.render(state)
            self.assertEqual(draw.call_count, 2)
            self.clock.advance(settings.validation.max_age_ns + 1)
            display.render(state)
            self.assertEqual(draw.call_count, 3)
            self.assertEqual(
                next(
                    row.status
                    for row in draw.call_args.args[1].live
                    if row.name == "SPEED"
                ),
                "STALE",
            )

    @unittest.skipUnless(find_spec("pygame"), "requires pygame-ce")
    def test_window_and_fullscreen_present_and_close_with_sdl(self) -> None:
        from dilemma_zone.adapters.outbound.view.hud_display import open_display

        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            for mode in (ViewMode.WINDOW, ViewMode.DISPLAY):
                settings = replace(self.settings, view=ViewSettings(mode=mode))
                with open_display(settings, self.clock) as display:
                    display.render(self.state)
                    pg = display.pg
                    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_d))
                    self.assertTrue(display.poll())
                    self.assertEqual(display.expanded, mode == ViewMode.WINDOW)
                    if mode == ViewMode.WINDOW:
                        pg.event.post(
                            pg.event.Event(
                                pg.MOUSEBUTTONDOWN, pos=(1050, 170), button=1
                            )
                        )
                        self.assertTrue(display.poll())
                        self.assertFalse(display.expanded)
                    self.assertEqual(
                        bool(display.screen.get_flags() & pg.FULLSCREEN),
                        mode == ViewMode.DISPLAY,
                    )
                    pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_ESCAPE))
                    self.assertFalse(display.poll())
                self.assertFalse(pg.display.get_init())
            settings = replace(
                self.settings,
                view=ViewSettings(mode=ViewMode.DISPLAY, display_index=99),
            )
            with (
                self.assertRaisesRegex(ValueError, "display_index"),
                open_display(settings, self.clock),
            ):
                pass
