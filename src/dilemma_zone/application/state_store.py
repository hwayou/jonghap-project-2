"""주행상태와 처리 결과를 버전별로 갱신하는 저장소."""

from dataclasses import replace
from threading import Condition, Event, RLock

from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import (
    DeliveryReceipt,
    Issue,
    Observation,
    SignalColor,
)
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.inbound import ReadDrivingStatePort
from dilemma_zone.application.ports.model_inference.dto import (
    ModelResult,
    PerceptionObservations,
    StopLineResult,
    TrafficResult,
)
from dilemma_zone.domain.values import Judgement

from .driving_state import (
    DilemmaZoneDecision,
    DrivingState,
    FrameOverlay,
    HardwareState,
    IntersectionPassage,
    PerceptionState,
    YellowResult,
)


class DrivingStateStore(ReadDrivingStatePort):
    """같은 세션의 관측·판정·전달 결과를 갱신하고 불변 스냅샷을 제공한다.

    상태 잠금은 조회·갱신 중에만 유지한다. 외부 포트를 호출할 때는 상태 잠금을
    풀어 다른 작업이 최신 상태를 읽거나 갱신할 수 있게 한다.
    """

    def __init__(self, session_id: str) -> None:
        if not session_id.strip():
            raise ValueError("a session ID is required")
        self._state = DrivingState(session_id=session_id)
        self._lock = RLock()
        self._frame_changed = Condition(self._lock)
        self.inference_lock = RLock()
        self.decision_lock = RLock()
        self.notification_lock = RLock()
        self.output_lock = RLock()

    def snapshot(self) -> DrivingState:
        with self._lock:
            return self._state

    def publish_frame(self, frame: CameraFrame) -> DrivingState:
        """원본 객체를 참조하는 새 스냅샷을 게시한다. 판정용 관측 버전은 유지한다."""
        with self._frame_changed:
            state = self._state
            if frame.meta.session_id != state.session_id:
                raise ValueError("camera frame belongs to another session")
            yellow = state.yellow_result
            intersection = state.intersection
            if state.latest_frame is not None:
                old, new = state.latest_frame.meta, frame.meta
                if (
                    old.configuration_id != new.configuration_id
                    or old.origin != new.origin
                    or old.calibration_id != new.calibration_id
                    or old.provider_id != new.provider_id
                    or old.source_at.clock_id != new.source_at.clock_id
                    or new.source_at.ns < old.source_at.ns
                ):
                    yellow = None
                    intersection = IntersectionPassage()
            self._state = replace(
                state,
                yellow_result=yellow,
                intersection=intersection,
                latest_frame=frame,
                frame_sequence=state.frame_sequence + 1,
                version=state.version + 1,
            )
            self._frame_changed.notify_all()
            return self._state

    def wait_for_frame(self, after: int, finished: Event) -> DrivingState | None:
        with self._frame_changed:
            self._frame_changed.wait_for(
                lambda: self._state.frame_sequence > after or finished.is_set()
            )
            return self._state if self._state.frame_sequence > after else None

    def finish_capture(self, finished: Event) -> None:
        """이번 실행의 대기를 종료한다. 아직 읽지 않은 마지막 프레임은 조회할 수 있다."""
        with self._frame_changed:
            finished.set()
            self._frame_changed.notify_all()

    def _publish(self, state: DrivingState) -> DrivingState:
        """속도 관측이 바뀌거나 새 검출 입력의 처리 결과가 게시되면 판정 입력 버전을 높인다."""
        previous = self._state
        changed = (
            state.speed != previous.speed
            or state.perception.input_sequence != previous.perception.input_sequence
        )
        self._state = replace(
            state,
            version=previous.version + 1,
            observation_version=previous.observation_version + int(changed),
        )
        return self._state

    def publish_hardware(self, hardware: HardwareState) -> DrivingState:
        with self._lock:
            return self._publish(replace(self._state, hardware=hardware))

    def publish_speed(
        self, speed: Observation[float] | None, *, hardware: HardwareState | None = None
    ) -> DrivingState:
        """선택된 속도 공급원의 관측을 저장한다. 센서 수집 회차는 수집 오류도 함께 게시한다."""
        with self._lock:
            state = self._state
            yellow = state.yellow_result
            if (
                yellow is not None
                and yellow.released is None
                and self._stopped(speed, state)
            ):
                assert speed is not None
                at = speed.meta.aligned_at or speed.meta.source_at
                if at.clock_id == yellow.at.clock_id and at.ns >= yellow.at.ns:
                    yellow = (
                        replace(yellow, released="stopped")
                        if yellow.committed
                        else None
                    )
            return self._publish(
                replace(
                    state,
                    yellow_result=yellow,
                    speed=speed,
                    hardware=state.hardware if hardware is None else hardware,
                )
            )

    @staticmethod
    def _stopped(speed: Observation[float] | None, state: DrivingState) -> bool:
        return (
            speed is not None
            and type(speed.value) in (float, int)
            and speed.value == 0
            and not speed.issues
            and speed.meta.session_id == state.session_id
        )

    def publish_perception(
        self,
        observations: PerceptionObservations,
        results: tuple[ModelResult, ...],
        input_sequence: int,
        issues: tuple[Issue, ...],
        *,
        input_frame: CameraFrame | None = None,
    ) -> bool:
        """더 큰 입력 순번의 추론 결과만 저장한다. 저장하면 True, 같은 순번이나 이전 순번이면 False를 반환한다."""
        with self._lock:
            s = self._state
            if input_sequence <= s.perception.input_sequence:
                return False
            overlays: dict[str, FrameOverlay] = {}
            if input_frame is not None:
                overlays = {
                    o.result.model_id: o
                    for o in s.perception.overlays
                    if o.age_on(input_frame) is not None
                }
                for result in results:
                    if isinstance(result, (TrafficResult, StopLineResult)):
                        overlays[result.model_id] = FrameOverlay(
                            result=result,
                            source=input_frame.meta,
                            size=(input_frame.rgb.width, input_frame.rgb.height),
                        )
            yellow = s.yellow_result
            signal = observations.signal
            if (
                yellow is not None
                and signal
                and signal.value
                and not signal.issues
                and signal.meta.session_id == s.session_id
            ):
                yellow = yellow.observe_signal(signal.value)
            tracks = next(
                (
                    r.light_tracks
                    for r in results
                    if isinstance(r, TrafficResult) and not r.issues
                ),
                None,
            )
            holding = (
                yellow is not None and yellow.committed and yellow.released is None
            )
            intersection = s.intersection.observe(tracks, fixed_group=holding)
            if intersection.passed and holding and yellow is not None:
                yellow = replace(yellow, released="passed")
            self._publish(
                replace(
                    s,
                    yellow_result=yellow,
                    intersection=intersection,
                    perception=PerceptionState(
                        observations=observations,
                        results=results,
                        input_sequence=input_sequence,
                        issues=issues,
                        overlays=tuple(overlays.values()),
                    ),
                )
            )
            return True

    def publish_decision(self, decision: DilemmaZoneDecision) -> bool:
        """판정을 저장하면 True를 반환한다.

        판정에 사용한 관측 버전이 현재 버전과 다르거나 같은 시계에서 판정 시각이
        기존 판정보다 이르면 기존 상태를 유지하고 False를 반환한다.
        """
        with self._lock:
            s = self._state
            if decision.observation_version != s.observation_version:
                return False
            old = s.decision
            if (
                old is not None
                and old.decided_at.clock_id == decision.decided_at.clock_id
                and old.decided_at.ns > decision.decided_at.ns
            ):
                return False
            yellow = s.yellow_result
            signal = s.perception.observations.signal
            if (
                (yellow is None or not yellow.committed)
                and decision.judgement
                not in (Judgement.UNDETERMINED, Judgement.OUT_OF_SCOPE)
                and decision.context
                and decision.yellow_event_id
                and signal
                and signal.value
                and signal.value.color == SignalColor.YELLOW
                and not self._stopped(s.speed, s)
            ):
                yellow = YellowResult(
                    decision.context,
                    decision.yellow_event_id,
                    decision.judgement,
                    decision.decided_at,
                )
            displayed = s.displayed_decision
            same_event = (
                displayed is not None
                and decision.yellow_event_id is not None
                and displayed.yellow_event_id == decision.yellow_event_id
                and displayed.decided_at.clock_id == decision.decided_at.clock_id
            )
            if (
                decision.judgement in (Judgement.STOP, Judgement.GO)
                and not same_event
                and s.active_display_decision(decision.decided_at) is None
            ):
                displayed = decision
            self._state = replace(
                s,
                yellow_result=yellow,
                version=s.version + 1,
                decision_version=s.decision_version + 1,
                decision=decision,
                displayed_decision=displayed,
            )
            return True

    def record_delivery(self, receipt: DeliveryReceipt, *, notification: bool) -> None:
        with self._lock:
            self._state = replace(
                self._state,
                version=self._state.version + 1,
                notification_delivery=receipt
                if notification
                else self._state.notification_delivery,
                output_delivery=self._state.output_delivery
                if notification
                else receipt,
            )

    def record_issue(self, issue: Issue | None) -> None:
        with self._lock:
            if self._state.recording_issue != issue:
                self._state = replace(
                    self._state,
                    version=self._state.version + 1,
                    recording_issue=issue,
                )


def record_evidence(
    store: DrivingStateStore, port: EvidencePort, record: EvidenceRecord
) -> None:
    """처리 근거를 기록한다. 실패하면 recording_issue에 사유를 남기고 다음 기록에 성공하면 지운다."""
    try:
        port.record(record)
    except Exception as exc:
        store.record_issue(
            Issue(code="recording_failed", detail=str(exc) or type(exc).__name__)
        )
    else:
        store.record_issue(None)
