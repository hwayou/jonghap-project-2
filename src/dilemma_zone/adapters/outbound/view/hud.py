"""시연 HUD의 색상·배치·합성 규칙으로 주행상태 스냅샷을 그린다."""

from dataclasses import dataclass, replace
from importlib import import_module
from textwrap import wrap
from typing import Any

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.observation_validation import ObservationValidator
from dilemma_zone.application.ports.common.dto import TimePoint
from dilemma_zone.application.ports.model_inference.dto import (
    ModelResult,
    SignalDetection,
    StopLineResult,
    TrafficResult,
)
from dilemma_zone.application.ports.model_inference.port import InputRegionProvider
from dilemma_zone.domain.values import Judgement

from .hud_inputs import InputRow, blocker_text, elapsed, input_rows

cv2 = import_module("cv2")
np = import_module("numpy")
type Frame = Any  # OpenCV BGR uint8 캔버스
type Color = tuple[int, int, int]
type RegionModels = tuple[tuple[str, InputRegionProvider], ...]
SIZE = (1280, 720)
INK = (38, 32, 25)
WHITE = (249, 248, 242)
MUTED = (182, 183, 173)
MINT = (151, 224, 107)
AMBER = (79, 208, 255)
RED = (105, 103, 255)
STOPLINE = (239, 111, 232)
CROSSWALK = (220, 154, 77)
# 8비트 채널값마다 기존 합성식의 결과를 한 번만 계산한다.
_PIXEL_VALUES = np.arange(256, dtype=np.uint8).reshape(256, 1, 1)
_MARKING_LUTS = {
    category: (_PIXEL_VALUES * 0.4 + np.asarray(color) * 0.6).astype(np.uint8)
    for category, color in ((2, CROSSWALK), (1, STOPLINE))
}
_PANEL_PIXELS = np.repeat(_PIXEL_VALUES, 3, axis=2)
_PANEL_LUT = cv2.addWeighted(_PANEL_PIXELS, 0.13, np.full_like(_PANEL_PIXELS, INK), 0.87, 0)
INPUT_REGIONS = {
    "traffic": ("TRAFFIC ROI", (245, 219, 66)),
    "stopline": ("STOP LINE ROI", STOPLINE),
}
VERDICTS = {
    Judgement.PASS_ONLY: ("GO", MINT),
    Judgement.STOP_ONLY: ("STOP", RED),
    Judgement.BOTH: ("BOTH", AMBER),
    Judgement.NEITHER: ("NEITHER", RED),
    Judgement.OUT_OF_SCOPE: ("STANDBY", MUTED),
    Judgement.UNDETERMINED: ("UNKNOWN", AMBER),
}


def label(
    img: Frame,
    text: str,
    xy: tuple[int, int],
    size: float,
    color: Color = WHITE,
    weight: int = 1,
) -> None:
    cv2.putText(
        img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA
    )


def panel(
    img: Frame, x: int, y: int, w: int, h: int, accent: tuple[int, int, int]
) -> None:
    roi = img[y : y + h, x : x + w]
    cv2.LUT(roi, _PANEL_LUT, dst=roi)
    cv2.rectangle(img, (x, y), (x + 3, y + h - 1), accent, -1)


def draw_road_markings(image: Frame, result: StopLineResult) -> None:
    """원본 좌표의 분할 마스크를 캔버스에 맞춰 시연 색상으로 합성한다."""
    mask = np.frombuffer(result.mask, np.uint8).reshape(result.height, result.width)
    mask = cv2.resize(mask, SIZE, interpolation=cv2.INTER_NEAREST)
    for category, lut in _MARKING_LUTS.items():
        selected = cv2.inRange(mask, category, category)
        x, y, w, h = cv2.boundingRect(selected)
        if w:
            region = image[y:y + h, x:x + w]
            cv2.copyTo(cv2.LUT(region, lut), selected[y:y + h, x:x + w], region)


def draw_signals(
    image: Frame, detections: list[SignalDetection], width: int, height: int
) -> None:
    occupied: list[tuple[int, int, int, int]] = []
    for d in detections:
        x0, y0, x1, y1 = np.rint(
            np.array(d.box_xyxy) * np.array([SIZE[0] / width, SIZE[1] / height] * 2)
        ).astype(int)
        color = {"red": RED, "green": MINT, "yellow": AMBER}.get(d.label, WHITE)
        cv2.rectangle(image, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
        text = f"{d.label.upper()} {d.score:.0%}"
        label_width = cv2.getTextSize(text, 0, 0.43, 1)[0][0]
        x = int(np.clip(x0, 0, SIZE[0] - label_width - 7))
        y = max(19, min(SIZE[1], y0 - 2))
        while y > 38 and any(
            x < right and x + label_width + 6 > left and y > top and y - 17 < bottom
            for left, top, right, bottom in occupied
        ):
            y -= 20
        occupied.append((x, y - 17, x + label_width + 6, y))
        if y < y0 - 4:
            cv2.line(image, (x + 2, y), (x0, y0), color, 1, cv2.LINE_AA)
        cv2.rectangle(image, (x, y - 17), (x + label_width + 6, y), INK, -1)
        label(image, text, (x + 3, y - 4), 0.43, color)


HUD_X = 916
HUD_W = 344
LAST_TOP = 139
LAST_BOTTOM = 290


def fitted(
    img: Frame, text: str, x: int, y: int, width: int, size: float, color: Color
) -> None:
    if cv2.getTextSize(text, 0, size, 1)[0][0] > width:
        while text and cv2.getTextSize(text + "...", 0, size, 1)[0][0] > width:
            text = text[:-1]
        text += "..."
    label(img, text, (x, y), size, color)


def status_color(status: str) -> Color:
    if status == "OK":
        return MINT
    if status in ("N/A", "OPT", "SKIP", "WAIT"):
        return MUTED
    return RED if status in ("FAIL", "MISMATCH", "INVALID", "CLOCK") else AMBER


def draw_rows(
    image: Frame, rows: tuple[InputRow, ...], x: int, y: int, width: int
) -> None:
    value_x = x + 126
    state_x = x + width - 87
    for i, row in enumerate(rows):
        line = y + 25 * i
        fitted(image, row.name, x, line, 122, 0.44, MUTED)
        fitted(image, row.value, value_x, line, state_x - value_x - 6, 0.46, WHITE)
        value = (row.age or "OK") if row.status == "OK" else row.status
        if row.status == "STALE" and row.age:
            value += " " + row.age
        fitted(image, value, state_x, line, 87, 0.43, status_color(row.status))


def possibility(value: bool | None) -> str:
    if value is None:
        return "--"
    return "YES" if value else "NO"


@dataclass(frozen=True, slots=True, kw_only=True)
class StatusPanel:
    judgement: Judgement | None
    live: tuple[InputRow, ...]
    last: Judgement | None
    last_age: str
    can_stop: bool | None
    can_pass: bool | None
    blockers: tuple[str, ...]
    yellow_result_age: str | None = None
    intersection_passed: bool = False
    scope_note: str = ""
    historical: tuple[InputRow, ...] = ()
    settings: tuple[str, ...] = ()
    expanded: bool = False
    scroll: int = 0
    interactive: bool = False

    @classmethod
    def read(
        cls,
        state: DrivingState,
        now: TimePoint,
        validator: ObservationValidator,
        *,
        interactive: bool = False,
        expanded: bool = False,
        scroll: int = 0,
    ) -> "StatusPanel":
        current = state.current_decision(now)
        decision = state.decision
        live = input_rows(
            state.observations,
            state,
            now,
            validator,
            model_times=tuple(
                dict.fromkeys(r.input_at for r in state.perception.results)
            ),
        )
        history: tuple[InputRow, ...] = ()
        settings: tuple[str, ...] = ()
        blockers: tuple[str, ...] = ()
        scope_note = ""
        result = decision.result if decision else None
        if decision is not None:
            diag = decision.diagnostics
            if diag and diag.scope_exit:
                signal = diag.observations.signal
                if diag.scope_exit == "non_yellow" and signal and signal.value:
                    scope_note = f"Signal is {signal.value.color.value.upper()}"
                elif diag.scope_exit == "yellow_ended":
                    scope_note = "Yellow interval ended"
                elif diag.scope_exit == "at_stop_line":
                    scope_note = "Vehicle at the stop line"
            snapshot_rows: tuple[InputRow, ...] = ()
            if diag is not None and (expanded or decision.issues):
                snapshot_rows = input_rows(
                    diag.observations,
                    state,
                    decision.decided_at,
                    ObservationValidator(diag.validation),
                    frozen=diag,
                )
            blockers = tuple(
                dict.fromkeys(
                    blocker_text(issue, diag, snapshot_rows)
                    for issue in decision.issues
                )
            )
            if expanded and diag is not None:
                history = snapshot_rows
                params = diag.parameters
                decel = (
                    f"{decision.request.deceleration_policy.deceleration_mps2:g} m/s2"
                    if decision.request
                    else "not available"
                    if any(
                        i.code == "deceleration_policy_failed" for i in decision.issues
                    )
                    else "not queried"
                )
                settings = (
                    f"Reaction time    {params.reaction_time_s:g} s",
                    f"Braking decel.   {decel}",
                    f"Time margin      {params.time_margin_s:g} s",
                    f"Distance margin  {params.distance_margin_m:g} m",
                    f"Max sample age   {diag.validation.max_age_ns / 1e9:g} s",
                )
                target = diag.observations.context
                if target:
                    settings += (
                        f"Approach: {target.approach_id or '--'}",
                        f"Signal / stop line: {target.signal_id or '--'} / {target.stop_line_id or '--'}",
                    )
                if decision.yellow_event_id:
                    settings += (f"Yellow event: {decision.yellow_event_id}",)
                if decision.request:
                    settings += (
                        f"Yellow remaining: {decision.request.yellow_remaining_s:.2f} s",
                    )
        yellow = state.yellow_result
        # 재계산 사이의 짧은 대기, 황색 종료, 적색 전환에는 출처를 표시해 이전 결과를 보여준다.
        # 실제 UNKNOWN 판정은 황색 중에 계속 표시한다.
        show_previous = False
        if yellow and decision and decision.yellow_event_id == yellow.event_id:
            pending = (
                current is None
                and decision.judgement == yellow.judgement
                and now.clock_id == decision.valid_until.clock_id
                and decision.decided_at.ns <= now.ns <= decision.valid_until.ns
            )
            show_previous = pending or bool(diag and diag.scope_exit == "yellow_ended")
        judgement = current.judgement if current else None
        held_age = None
        passed = state.intersection.passed
        if passed:
            judgement = Judgement.OUT_OF_SCOPE
            scope_note = "Tracked lights absent for 1 s"
        elif (
            yellow
            and yellow.released is not None
            and decision
            and decision.yellow_event_id == yellow.event_id
        ):
            # 종료된 사건은 다음 판정 작업이 끝날 때까지도 다시 표시하지 않는다.
            judgement = Judgement.OUT_OF_SCOPE
            scope_note = "Vehicle stopped" if yellow.released == "stopped" else "Intersection passed"
        elif (
            yellow
            and yellow.released is None
            and (yellow.committed or yellow.red_seen or show_previous)
        ):
            judgement = yellow.judgement
            held_age = elapsed(yellow.at, now)
        return cls(
            judgement=judgement,
            yellow_result_age=held_age,
            intersection_passed=passed,
            live=live,
            last=decision.judgement if decision else None,
            last_age=elapsed(decision.decided_at, now) if decision else "",
            can_stop=result.can_stop if result else None,
            can_pass=result.can_pass if result else None,
            blockers=blockers,
            scope_note=scope_note,
            historical=history,
            settings=settings,
            expanded=expanded,
            scroll=scroll,
            interactive=interactive,
        )

    def draw(self, image: Frame) -> None:
        status, color = (
            VERDICTS[self.judgement] if self.judgement is not None else ("WAIT", MUTED)
        )
        left = HUD_X + 16
        panel(image, HUD_X, 20, HUD_W, 108, color)
        heading = "DECISION"
        if self.intersection_passed:
            heading, status = "INTERSECTION", "PASSED"
        if self.yellow_result_age is not None:
            heading = f"YELLOW RESULT   {self.yellow_result_age} ago"
        label(image, heading, (left, 46), 0.52, MUTED)
        label(image, status, (left - 1, 104), 1.62, color, 3)

        panel(image, HUD_X, LAST_TOP, HUD_W, LAST_BOTTOM - LAST_TOP, MUTED)
        caption = (
            "LATEST CHECK" if self.yellow_result_age is not None else "LAST DECISION"
        )
        label(image, caption, (left, 164), 0.52, WHITE, 2)
        last_text = VERDICTS[self.last][0] if self.last is not None else "--"
        last_text += f"  {self.last_age} ago" if self.last_age else ""
        fitted(image, last_text, left + 151, 164, 165, 0.43, MUTED)
        label(
            image, f"CAN STOP   {possibility(self.can_stop)}", (left, 192), 0.52, WHITE
        )
        label(
            image,
            f"CAN PASS   {possibility(self.can_pass)}",
            (left + 166, 192),
            0.52,
            WHITE,
        )
        cv2.line(image, (left, 202), (HUD_X + HUD_W - 16, 202), (82, 79, 73), 1)
        caption = "BLOCKED BY" if self.blockers else "CHECK"
        label(image, caption, (left, 222), 0.43, MUTED)
        if self.interactive:
            label(image, "[D] DETAILS", (left + 228, 222), 0.40, MUTED)
        reasons = self.blockers
        if not reasons:
            if self.last is None:
                reasons = ("Awaiting first decision",)
            elif self.scope_note or self.last == Judgement.OUT_OF_SCOPE:
                reasons = (self.scope_note or "Outside judgement scope",)
            else:
                reasons = ("No blocking issue reported",)
        for i, reason in enumerate(reasons[:2]):
            suffix = f" (+{len(reasons) - 2})" if i == 1 and len(reasons) > 2 else ""
            fitted(
                image,
                reason + suffix,
                left,
                248 + 25 * i,
                HUD_W - 28,
                0.48,
                AMBER if self.blockers else MUTED,
            )

        panel(image, HUD_X, 302, HUD_W, 298, MINT)
        label(image, "LIVE INPUTS", (left, 329), 0.52, WHITE, 2)
        label(image, "VALUE", (left + 126, 353), 0.40, MUTED)
        label(image, "AGE / STATE", (left + HUD_W - 119, 353), 0.40, MUTED)
        draw_rows(image, self.live, left, 380, HUD_W - 32)

        if self.expanded:
            self._draw_details(image)

    def _draw_details(self, image: Frame) -> None:
        # The frozen report opens to the left so the live rows remain visible.
        x, y, w = 470, LAST_TOP, HUD_X - 480
        panel(image, x, y, w, 564, AMBER)
        left = x + 16
        label(image, "AT DECISION", (left, y + 28), 0.62, WHITE, 2)
        label(image, "[D] CLOSE", (x + w - 102, y + 27), 0.43, MUTED)
        if not self.historical:
            label(
                image, "No input record for this decision", (left, y + 65), 0.52, MUTED
            )
            return
        draw_rows(image, self.historical, left, y + 62, w - 32)
        lines = self.detail_lines
        offset = min(self.scroll, self.max_scroll)
        if self.max_scroll:
            label(
                image,
                f"[UP/DOWN]   {offset + 1}-{offset + 10}/{len(lines)}",
                (left, y + 295),
                0.41,
                MUTED,
            )
        for i, line in enumerate(lines[offset : offset + 10]):
            fitted(image, line, left, y + 324 + 23 * i, w - 32, 0.49, WHITE)

    @property
    def detail_lines(self) -> tuple[str, ...]:
        sections = ("BLOCKED BY", *self.blockers) if self.blockers else ()
        return tuple(
            line
            for text in (*sections, "CALCULATION SETTINGS", *self.settings)
            for line in wrap(text, 42)
        )

    @property
    def max_scroll(self) -> int:
        return max(0, len(self.detail_lines) - 10)


def draw_input_regions(image: Frame, models: RegionModels, width: int, height: int) -> None:
    for role, model in models:
        try:
            x0, y0, x1, y1 = model.input_region(width, height)
        except ValueError:
            # 이 해상도를 받지 못하는 모델에는 표시할 입력 영역이 없다.
            continue
        x = round(x0 * SIZE[0] / width)
        y = round(y0 * SIZE[1] / height)
        right = round(x1 * SIZE[0] / width) - 1
        bottom = round(y1 * SIZE[1] / height) - 1
        if right < x or bottom < y:
            continue
        text, color = INPUT_REGIONS[role]
        cv2.rectangle(image, (x, y), (right, bottom), INK, 4)
        cv2.rectangle(image, (x, y), (right, bottom), color, 2)
        caption_y = y + 19 if role == "traffic" else bottom - 6
        xy = (x + 6, caption_y)
        label(image, text, xy, 0.5, INK, 4)
        label(image, text, xy, 0.5, color, 1)


def draw_hud(state: DrivingState, status: StatusPanel, region_models: RegionModels = ()) -> Frame:
    frame = state.latest_frame
    assert frame is not None
    rgb = frame.rgb
    if rgb.encoding != "rgb8":
        raise ValueError(f"HUD requires rgb8, got {rgb.encoding}")
    source = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3)
    image = cv2.cvtColor(
        cv2.resize(source, SIZE, interpolation=cv2.INTER_LINEAR), cv2.COLOR_RGB2BGR
    )
    at = frame.meta.aligned_at or frame.meta.source_at
    held: list[str] = []
    if state.perception.overlays:
        visible: list[ModelResult] = []
        for overlay in state.perception.overlays:
            age_ns = overlay.age_on(frame)
            if age_ns is None:
                continue
            visible.append(overlay.result)
            if (
                overlay.result.frame_id != frame.meta.record_id
                or overlay.result.input_at != at
                or age_ns > 0
            ):
                name = "Traffic" if isinstance(overlay.result, TrafficResult) else "Stop line"
                held.append(f"{name} {age_ns / 1e6:.0f} ms")
    else:
        # 출처 메타데이터가 없는 결과는 해당 프레임에만 표시한다.
        visible = [r for r in state.frame_results if r.input_at == at]
    detections: list[SignalDetection] = []
    for result in visible:
        if isinstance(result, TrafficResult):
            signal = result.observations.signal
            for index, detection in enumerate(result.detections):
                if index == result.target_index and signal is not None:
                    if signal.value is None or signal.meta.confidence is None:
                        continue
                    detection = replace(
                        detection, label=signal.value.color.value, score=signal.meta.confidence
                    )
                detections.append(detection)
        elif isinstance(result, StopLineResult) and (result.width, result.height) == (
            rgb.width,
            rgb.height,
        ):
            draw_road_markings(image, result)
    draw_input_regions(image, region_models, rgb.width, rgb.height)
    draw_signals(image, detections, rgb.width, rgb.height)
    if held:
        text = "HELD   " + "  /  ".join(held)
        xy = (14, SIZE[1] - 30)
        label(image, text, xy, 0.55, INK, 4)
        label(image, text, xy, 0.55, AMBER, 1)
    status.draw(image)
    return image
