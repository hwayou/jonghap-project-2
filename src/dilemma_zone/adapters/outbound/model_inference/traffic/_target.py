"""직진 대상 신호등을 선택·추적하고 판정용 관측을 생성한다."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from dilemma_zone.application.ports.common.dto import (
    DrivingContext,
    Issue,
    Movement,
    Observation,
    SignalColor,
    SignalState,
    SignalTiming,
    TimePoint,
)
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    PerceptionObservations,
)
from dilemma_zone.settings import SignalTargetSettings

from .._observations import approach_id, observation_meta

if TYPE_CHECKING:
    from dilemma_zone.application.ports.model_inference.dto import SignalDetection

type Box = tuple[float, float, float, float]


def _overlap(a: Box, b: Box) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


class SignalTargetTracker:
    """ROI 안에서 유일한 신호를 선택한 뒤 박스 IoU로 같은 신호를 추적한다."""

    def __init__(
        self,
        settings: SignalTargetSettings,
        *,
        replay_yellow_duration_s: float | None = None,
    ) -> None:
        self.settings = settings
        self._replay_yellow_duration_s = replay_yellow_duration_s
        self._source: tuple[str, str, str, str | None, str, str] | None = None
        self._sequence = 0
        self._source_ns = -1
        self._track = 0
        self._forget()

    def _forget(self) -> None:
        self._box: Box | None = None
        self._confirmed = SignalColor.UNKNOWN
        self._confirmed_ns = -1
        self._previous = SignalColor.UNKNOWN
        self._yellow: tuple[str, TimePoint] | None = None

    def _candidate(self, box: Box, width: int, height: int) -> bool:
        if self._box is not None:
            return _overlap(self._box, box) >= 0.20
        x, y = (box[0] + box[2]) / (2 * width), (box[1] + box[3]) / (2 * height)
        x0, y0, x1, y1 = self.settings.signal_roi
        return x0 <= x <= x1 and y0 <= y <= y1

    def observe(
        self, request: ModelInput, detections: tuple[SignalDetection, ...]
    ) -> PerceptionObservations:
        frame = request.frame
        meta = frame.meta
        at = meta.aligned_at or meta.source_at
        source = (
            meta.session_id,
            meta.origin,
            meta.provider_id,
            meta.configuration_id,
            meta.source_at.clock_id,
            at.clock_id,
        )
        # 파일 카메라의 촬영 순번에는 추론 워커가 건너뛴 프레임도 포함된다.
        prefix, _, number = meta.record_id.rpartition("-")
        seq = (
            int(number)
            if prefix == "frame" and number.isdecimal()
            else request.sequence
        )
        ns = meta.source_at.ns
        if (
            source != self._source
            or seq <= self._sequence
            or ns < self._source_ns
            or ns - self._confirmed_ns > round(self.settings.signal_hold_s * 1e9)
        ):
            self._forget()
        if seq != self._sequence + 1:
            self._previous = SignalColor.UNKNOWN
        self._source, self._sequence, self._source_ns = source, seq, ns
        candidates = [
            d
            for d in detections
            if self._candidate(d.box_xyxy, frame.rgb.width, frame.rgb.height)
        ]
        raw = SignalColor.UNKNOWN
        issue = None
        if not candidates:
            issue = Issue(
                code="signal_not_found",
                detail="no matching signal in the target area",
            )
        elif len(candidates) > 1:
            issue = Issue(code="ambiguous_signal", detail="multiple matching signals")
        elif candidates[0].label not in ("red", "yellow", "green"):
            issue = Issue(code="unsupported_signal", detail=candidates[0].label)
        else:
            raw = SignalColor(candidates[0].label)
            if (
                self._confirmed == SignalColor.YELLOW
                and raw != SignalColor.YELLOW
                and raw != self._previous
            ):
                issue = Issue(
                    code="pending_signal_transition",
                    detail="awaiting a second non-yellow sample",
                )
            else:
                if self._box is None:
                    self._track += 1
                if raw != SignalColor.YELLOW:
                    self._yellow = None
                elif self._previous == self._confirmed == SignalColor.GREEN:
                    self._yellow = (
                        f"S{self._track}:{meta.record_id}",
                        meta.source_at if meta.origin == "replay" else at,
                    )
                self._confirmed, self._confirmed_ns, self._box = (
                    raw,
                    ns,
                    candidates[0].box_xyxy,
                )
        self._previous = raw

        approach = approach_id(meta)
        # 추적용 박스는 잠시 기억해도 이번 프레임에서 확인 못 한 신호 ID·색은 게시하지 않는다.
        signal_id = f"S{self._track}" if issue is None else None
        context = DrivingContext(
            approach_id=approach,
            movement=Movement.STRAIGHT,
            signal_id=signal_id,
            stop_line_id=f"{approach}-line",
        )
        direction = Observation(
            value=context,
            meta=observation_meta(meta, "target", "signal-target", approach),
        )
        signal_meta = observation_meta(meta, "signal", "signal-track", signal_id)
        if issue is not None:
            return PerceptionObservations(
                direction=direction,
                signal=Observation(value=None, meta=signal_meta, issues=(issue,)),
            )
        assert signal_id is not None
        event, start = self._yellow or (None, None)
        signal = SignalState(
            approach_id=approach,
            movement=context.movement,
            signal_id=signal_id,
            color=raw,
            yellow_event_id=event,
            yellow_started_at=start,
        )
        return PerceptionObservations(
            direction=direction,
            signal=Observation(
                value=signal, meta=replace(signal_meta, confidence=candidates[0].score)
            ),
            timing=Observation(
                value=SignalTiming(
                    signal_id=signal_id,
                    movement=context.movement,
                    yellow_duration_s=self._replay_yellow_duration_s,
                ),
                meta=observation_meta(meta, "duration", "clip-assumption", signal_id),
            )
            if self._replay_yellow_duration_s is not None and meta.origin == "replay"
            else None,
        )
