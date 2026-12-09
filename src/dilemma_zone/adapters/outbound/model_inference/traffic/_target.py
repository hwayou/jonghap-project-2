"""직진 대상 신호등을 선택·추적하고 판정용 관측을 생성한다."""

from __future__ import annotations

from dataclasses import dataclass, replace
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
    LIGHT_ABSENCE_NS,
    LightTracks,
    ModelInput,
    PerceptionObservations,
)
from dilemma_zone.settings import SignalTargetSettings

from .._observations import approach_id, observation_meta
from ._hmm import COLORS, SignalColorHMM

if TYPE_CHECKING:
    from dilemma_zone.application.ports.model_inference.dto import SignalDetection

type Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class YellowOnset:
    event_id: str
    first_yellow: TimePoint
    uncertainty_ns: int


def _overlap(a: Box, b: Box) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def _near_same_size(a: Box, b: Box, radius: float) -> bool:
    """작은 박스는 몇 픽셀만 이동해도 겹침이 사라지므로 중심과 크기도 비교한다."""
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    if min(aw, ah, bw, bh) <= 0 or not (0.5 <= bw / aw <= 2 and 0.5 <= bh / ah <= 2):
        return False
    dx = (a[0] + a[2] - b[0] - b[2]) / (aw + bw)
    dy = (a[1] + a[3] - b[1] - b[3]) / (ah + bh)
    return dx * dx + dy * dy <= radius * radius


class _LightTracks:
    """색 변화와 검출 순서에 관계없이 검출 상자를 일대일로 연결한다."""

    def __init__(self) -> None:
        self.boxes: dict[int, tuple[Box, int | None, bool]] = {}
        self.next_id = 1

    def update(
        self, detections: tuple[SignalDetection, ...], at: TimePoint
    ) -> LightTracks:
        matches = []
        for track, (previous, _, _) in self.boxes.items():
            for i, detection in enumerate(detections):
                box = detection.box_xyxy
                overlap = _overlap(previous, box)
                if overlap >= 0.2 or _near_same_size(previous, box, 1):
                    dx = (previous[0] + previous[2]) - (box[0] + box[2])
                    dy = (previous[1] + previous[3]) - (box[1] + box[3])
                    matches.append((-overlap, dx * dx + dy * dy, track, i))
        visible: set[int] = set()
        assigned: set[int] = set()
        for _, _, track, i in sorted(matches):
            if track not in visible and i not in assigned:
                self.boxes[track] = (detections[i].box_xyxy, None, True)
                visible.add(track)
                assigned.add(i)
        for i, detection in enumerate(detections):
            if i not in assigned:
                self.boxes[self.next_id] = (detection.box_xyxy, None, False)
                visible.add(self.next_id)
                self.next_id += 1
        for track in self.boxes.keys() - visible:
            box, since, confirmed = self.boxes[track]
            if not confirmed or (since is not None and at.ns - since >= LIGHT_ABSENCE_NS):
                del self.boxes[track]
            elif since is None:
                self.boxes[track] = (box, at.ns, True)
        confirmed_ids = frozenset(i for i, (_, _, confirmed) in self.boxes.items() if confirmed)
        return LightTracks(at, confirmed_ids.intersection(visible), confirmed_ids)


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
        self._source: tuple[str, str, str, str | None, str | None, str, str] | None = None
        self._sequence = 0
        self._source_ns = -1
        self._lights = _LightTracks()
        self.light_tracks: LightTracks | None = None
        self._track = 0
        self._forget()

    def _forget(self) -> None:
        self._box: Box | None = None
        self._filter = SignalColorHMM(self.settings)
        self._matched_ns = -1
        self._last_green: tuple[int, TimePoint] | None = None
        self._onset: YellowOnset | None = None
        self._yellow: YellowOnset | None = None
        self._last_observation: PerceptionObservations | None = None
        self.target_index: int | None = None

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
            meta.calibration_id,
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
        if source != self._source or seq <= self._sequence or ns < self._source_ns:
            self._lights.boxes.clear()
        track_at = meta.source_at if meta.origin == "replay" else at
        self.light_tracks = self._lights.update(detections, track_at)
        hold_ns = round(self.settings.signal_hold_s * 1e9)
        age_ns = ns - self._matched_ns
        if (
            source != self._source
            or seq <= self._sequence
            or ns < self._source_ns
            or ns - self._source_ns > hold_ns
            or (age_ns > hold_ns and self._last_observation is None)
            or age_ns > hold_ns + round(self.settings.signal_reacquire_grace_s * 1e9)
        ):
            self._forget()
        self._source, self._sequence, self._source_ns = source, seq, ns
        candidates = [
            index
            for index, d in enumerate(detections)
            if self._candidate(d.box_xyxy, frame.rgb.width, frame.rgb.height)
        ]
        if not candidates and self._box is not None:
            # 미관측 시간이 길수록 중심 이동을 허용하되 두 박스 길이 안에서만 복구한다.
            radius = 1 + min(1.0, age_ns / max(hold_ns, 1))
            candidates = [
                i for i, d in enumerate(detections) if _near_same_size(self._box, d.box_xyxy, radius)
            ]
        raw = SignalColor.UNKNOWN
        self.target_index = None
        issue = None
        if not candidates:
            # 잠시 가려진 동안에는 실제 관측의 시각·출처를 그대로 쓴다.
            if self._last_observation is not None and age_ns <= hold_ns:
                return self._last_observation
            issue = Issue(
                code="signal_not_found",
                detail="no matching signal in the target area",
            )
        elif len(candidates) > 1:
            issue = Issue(code="ambiguous_signal", detail="multiple matching signals")
        elif (detection := detections[candidates[0]]).label not in COLORS:
            issue = Issue(code="unsupported_signal", detail=detection.label)
        elif not 0 < detection.score <= 1:
            issue = Issue(code="invalid_signal_score", detail=str(detection.score))
        else:
            self.target_index = candidates[0]
            raw = SignalColor(detection.label)
            previous_color = self._filter.color
            dt_s = 0.0 if self._box is None else (ns - self._matched_ns) / 1e9
            if self._box is None:
                self._track += 1
            self._box, self._matched_ns = detection.box_xyxy, ns
            self._filter.update(raw, detection.score, dt_s)
            stamp = meta.source_at if meta.origin == "replay" else at
            if raw == SignalColor.YELLOW and previous_color == SignalColor.GREEN and self._last_green:
                green_seq, green_stamp = self._last_green
                gap = stamp.ns - green_stamp.ns
                if green_stamp.clock_id == stamp.clock_id and 0 <= gap <= hold_ns:
                    self._onset = YellowOnset(
                        f"S{self._track}:{meta.record_id}", stamp, 0 if seq == green_seq + 1 else gap
                    )
            self._last_green = (seq, stamp) if raw == self._filter.color == SignalColor.GREEN else None
            if self._filter.color == SignalColor.YELLOW:
                if previous_color != SignalColor.YELLOW:
                    self._yellow = self._onset
            else:
                self._yellow = None
            if self._filter.color == SignalColor.UNKNOWN:
                issue = Issue(code="pending_signal_transition", detail="insufficient color evidence")
        if raw in (SignalColor.GREEN, SignalColor.RED):
            self._onset = None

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
            if issue.code != "signal_not_found":
                self._last_observation = None
                self._last_green = None
                self._onset = None
            return PerceptionObservations(
                direction=direction,
                signal=Observation(value=None, meta=signal_meta, issues=(issue,)),
            )
        assert signal_id is not None
        onset = self._yellow
        signal = SignalState(
            approach_id=approach,
            movement=context.movement,
            signal_id=signal_id,
            color=self._filter.color,
            yellow_event_id=onset.event_id if onset else None,
            yellow_started_at=onset.first_yellow if onset else None,
            yellow_start_uncertainty_ns=onset.uncertainty_ns if onset else 0,
        )
        self._last_observation = PerceptionObservations(
            direction=direction,
            signal=Observation(
                value=signal, meta=replace(signal_meta, confidence=self._filter.posterior[signal.color])
            ),
            timing=Observation(
                value=SignalTiming(
                    signal_id=signal_id,
                    movement=context.movement,
                    yellow_duration_s=self._replay_yellow_duration_s,
                ),
                meta=observation_meta(
                    meta, "duration",
                    "clip-assumption" if meta.origin == "replay" else "configured-yellow-duration",
                    signal_id,
                ),
            )
            if self._replay_yellow_duration_s is not None
            else None,
        )
        return self._last_observation
