"""관측·판정·전달 결과를 담는 주행상태."""

from dataclasses import dataclass, field, replace
from typing import Literal

from dilemma_zone.application.policies import (
    DilemmaParameters,
    SkewCheck,
    ValidationPolicy,
)
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import (
    DeliveryReceipt,
    DrivingContext,
    DrivingObservations,
    Issue,
    Observation,
    ObservationMeta,
    SignalColor,
    SignalState,
    TimePoint,
)
from dilemma_zone.application.ports.dilemma_zone_conditions.dto import (
    DilemmaZoneInput,
    DilemmaZoneResult,
)
from dilemma_zone.application.ports.model_inference.dto import (
    LIGHT_ABSENCE_NS,
    LightTracks,
    ModelResult,
    PerceptionObservations,
    StopLineResult,
    TrafficResult,
)
from dilemma_zone.domain.values import Judgement, NotificationIntent

DECISION_DISPLAY_NS = 5_000_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class HardwareState:
    issues: tuple[Issue, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class FrameOverlay:
    result: TrafficResult | StopLineResult
    source: ObservationMeta
    size: tuple[int, int]

    def age_on(self, frame: CameraFrame) -> int | None:
        """표시 프레임과 이 결과의 촬영 시차(ns). 좌표계나 시간축이 다르면 생략한다."""
        current, source = frame.meta, self.source
        at = current.aligned_at or current.source_at
        if (
            self.size != (frame.rgb.width, frame.rgb.height)
            or current.session_id != source.session_id
            or current.provider_id != source.provider_id
            or current.origin != source.origin
            or current.configuration_id != source.configuration_id
            or current.calibration_id != source.calibration_id
            or current.source_at.clock_id != source.source_at.clock_id
            or current.source_at.ns < source.source_at.ns
            or at.clock_id != self.result.input_at.clock_id
            or at.ns < self.result.input_at.ns
        ):
            return None
        return current.source_at.ns - source.source_at.ns


@dataclass(frozen=True, slots=True, kw_only=True)
class PerceptionState:
    observations: PerceptionObservations = field(default_factory=PerceptionObservations)
    results: tuple[ModelResult, ...] = ()
    input_sequence: int = 0
    issues: tuple[Issue, ...] = ()
    overlays: tuple[FrameOverlay, ...] = ()


type ScopeExit = Literal["non_yellow", "yellow_ended", "at_stop_line"]


@dataclass(frozen=True, slots=True, kw_only=True)
class DecisionDiagnostics:
    """해당 회차에서 본 관측, 계산 입력 검증 단계 도달 여부와 실제 관측 간 시차."""

    observations: DrivingObservations
    calculation_inputs_checked: bool
    skew_ns: int | None
    validation: ValidationPolicy
    parameters: DilemmaParameters
    scope_exit: ScopeExit | None = None
    skew_limit_ns: int | None = None

    @property
    def skew(self) -> SkewCheck | None:
        if self.skew_ns is None:
            return None
        limit = (
            self.validation.max_skew_ns
            if self.skew_limit_ns is None
            else self.skew_limit_ns
        )
        return SkewCheck(self.skew_ns, limit)


@dataclass(frozen=True, slots=True, kw_only=True)
class DilemmaZoneDecision:
    """특정 관측 버전과 황색 신호 사건에 대한 판정, 요구 알림, 판정 근거를 담는다."""

    observation_version: int
    context: DrivingContext | None
    yellow_event_id: str | None
    decided_at: TimePoint
    valid_until: TimePoint
    judgement: Judgement
    notification: NotificationIntent
    issues: tuple[Issue, ...]
    request: DilemmaZoneInput | None = None
    result: DilemmaZoneResult | None = None
    diagnostics: DecisionDiagnostics | None = None


@dataclass(frozen=True, slots=True)
class IntersectionPassage:
    """같은 교차로에서 추적하던 신호등 전체의 연속 미검출 시간을 기록한다."""

    light_ids: frozenset[int] = frozenset()
    absent_since: TimePoint | None = None
    passed: bool = False

    def observe(
        self, tracks: LightTracks | None, *, fixed_group: bool
    ) -> "IntersectionPassage":
        if tracks is None:
            # 추론 오류는 신호등이 보이지 않았다는 관측이 아니다.
            return (
                replace(self, absent_since=None)
                if self.absent_since and not self.passed
                else self
            )
        if not self.light_ids or self.passed:
            if tracks.visible:
                return IntersectionPassage(tracks.visible)
            return self
        if not self.light_ids.isdisjoint(tracks.visible):
            ids = self.light_ids if fixed_group else tracks.active
            return IntersectionPassage(ids)
        since = self.absent_since
        if (
            since is None
            or since.clock_id != tracks.at.clock_id
            or tracks.at.ns < since.ns
        ):
            return replace(self, absent_since=tracks.at)
        if tracks.at.ns - since.ns >= LIGHT_ABSENCE_NS:
            return replace(self, passed=True)
        return self


@dataclass(frozen=True, slots=True)
class YellowResult:
    """같은 접근로의 황색 판정 표시와 신호등 미검출에 따른 통과 추정 상태."""

    context: DrivingContext
    event_id: str
    judgement: Judgement
    at: TimePoint
    red_seen: bool = False
    released: Literal["stopped", "passed"] | None = None

    @property
    def committed(self) -> bool:
        return self.judgement in (Judgement.STOP, Judgement.GO)

    def observe_signal(self, signal: SignalState) -> "YellowResult | None":
        if self.committed:
            # 같은 접근로에서 재검출된 트랙이나 신호 색만으로 통과를 추정하지 않는다.
            if (signal.approach_id, signal.movement) == (
                self.context.approach_id,
                self.context.movement,
            ):
                if (
                    self.released is not None
                    and signal.color == SignalColor.YELLOW
                    and signal.yellow_event_id is not None
                    and signal.yellow_event_id != self.event_id
                ):
                    return None
                return self
            return None
        if (signal.approach_id, signal.movement, signal.signal_id) != (
            self.context.approach_id,
            self.context.movement,
            self.context.signal_id,
        ):
            return None
        if signal.color == SignalColor.RED:
            return self if self.red_seen else replace(self, red_seen=True)
        if signal.color == SignalColor.GREEN or (
            signal.color == SignalColor.YELLOW
            and (self.red_seen or signal.yellow_event_id != self.event_id)
        ):
            return None
        return self


@dataclass(frozen=True, slots=True, kw_only=True)
class DrivingState:
    """한 세션의 관측·판정·전달 결과를 담은 불변 스냅샷이다.

    decision은 마지막으로 저장한 판정이다. 지금도 유효한지는 current_decision()으로 확인한다.
    """

    session_id: str
    latest_frame: CameraFrame | None = field(default=None, repr=False, compare=False)
    speed: Observation[float] | None = None
    frame_sequence: int = 0
    version: int = 0
    observation_version: int = 0
    decision_version: int = 0
    hardware: HardwareState = field(default_factory=HardwareState)
    perception: PerceptionState = field(default_factory=PerceptionState)
    intersection: IntersectionPassage = field(default_factory=IntersectionPassage)
    yellow_result: YellowResult | None = None
    decision: DilemmaZoneDecision | None = None
    displayed_decision: DilemmaZoneDecision | None = None
    notification_delivery: DeliveryReceipt | None = None
    output_delivery: DeliveryReceipt | None = None
    recording_issue: Issue | None = None

    @property
    def frame_results(self) -> tuple[ModelResult, ...]:
        """현재 영상에 겹쳐 그릴 수 있는 모델 결과를 반환한다."""
        frame = self.latest_frame
        if frame is None:
            return ()
        return tuple(
            result
            for result in self.perception.results
            if result.frame_id == frame.meta.record_id
        )

    @property
    def observations(self) -> DrivingObservations:
        p = self.perception.observations
        return DrivingObservations(
            speed=self.speed,
            direction=p.direction,
            signal=p.signal,
            timing=p.timing,
            motion=p.motion,
        )

    def active_display_decision(self, now: TimePoint) -> DilemmaZoneDecision | None:
        decision = self.displayed_decision
        if (
            decision is not None
            and decision.decided_at.clock_id == now.clock_id
            and 0 <= now.ns - decision.decided_at.ns < DECISION_DISPLAY_NS
        ):
            return decision
        return None

    def current_decision(self, now: TimePoint) -> DilemmaZoneDecision | None:
        """관측 버전과 시계가 일치하고 now가 판정 시각부터 만료 시각 사이면 판정을 반환한다.

        시작과 끝 시각을 모두 포함한다. 판정이 없거나 조건을 벗어나면 None을 반환한다.
        """
        decision = self.decision
        if (
            decision is not None
            and decision.observation_version == self.observation_version
            and (
                decision.decided_at.clock_id
                == now.clock_id
                == decision.valid_until.clock_id
            )
            and decision.decided_at.ns <= now.ns <= decision.valid_until.ns
        ):
            return decision
        return None
