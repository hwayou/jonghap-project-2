from collections.abc import Callable
from dataclasses import replace
from typing import TypeVar

from dilemma_zone.application.contracts import (
    DrivingObservations,
    DrivingState,
    EvidenceRecord,
    Issue,
    MotionObservations,
    Observation,
)
from dilemma_zone.application.ports.inbound import CollectDrivingStatePort
from dilemma_zone.application.ports.outbound import (
    ClockPort,
    EvidencePort,
    ReadDirectionPort,
    ReadMotionPort,
    ReadSignalPort,
    ReadSignalTimingPort,
    ReadSpeedObservationPort,
)
from dilemma_zone.application.state import DrivingStateStore, record_evidence

T = TypeVar("T")


class CollectDrivingStateService(CollectDrivingStatePort):
    """UC-01. 수집·형식 경계만 담당하며 판정 포트·알림 정책을 알지 못한다."""

    def __init__(
        self,
        *,
        store: DrivingStateStore,
        clock: ClockPort,
        direction: ReadDirectionPort,
        speed: ReadSpeedObservationPort,
        signal: ReadSignalPort,
        motion: ReadMotionPort,
        timing: ReadSignalTimingPort,
        evidence: EvidencePort,
    ) -> None:
        self.store = store
        self.clock = clock
        self.direction = direction
        self.speed = speed
        self.signal = signal
        self.motion = motion
        self.timing = timing
        self.evidence = evidence

    def _read(
        self,
        name: str,
        reader: Callable[[], Observation[T] | None],
        previous: Observation[T] | None,
        issues: list[Issue],
    ) -> Observation[T] | None:
        try:
            current = reader()
        except Exception as exc:
            issues.append(Issue(code="collection_failed", detail=f"{name}: {exc}"))
            return None
        # None means no new sample; an explicit missing sample carries its reason.
        if current is None:
            return previous
        if current.meta.session_id != self.store.snapshot().session_id:
            issues.append(Issue(code="session_mismatch", detail=name))
            return None
        if previous is not None:
            a = previous.meta.aligned_at or previous.meta.source_at
            b = current.meta.aligned_at or current.meta.source_at
            if a.clock_id == b.clock_id and b.ns < a.ns:
                issues.append(Issue(code="out_of_order", detail=name))
                return previous
        return current

    def collect(self) -> DrivingState:
        with self.store.collection_lock:
            previous = self.store.snapshot().observations
            issues: list[Issue] = []
            direction = self._read(
                "direction", self.direction.read_direction, previous.direction, issues
            )
            context = direction.value if direction is not None else None
            speed = self._read("speed", self.speed.read_speed, previous.speed, issues)
            signal = self._read(
                "signal",
                lambda: self.signal.read_signal(context),
                previous.signal,
                issues,
            )
            timing = self._read(
                "timing",
                lambda: self.timing.read_timing(context),
                previous.timing,
                issues,
            )
            try:
                motion = self.motion.read_motion(context)
            except Exception as exc:
                issues.append(Issue(code="collection_failed", detail=f"motion: {exc}"))
                motion = MotionObservations()
                old_motion = MotionObservations()
            else:
                old_motion = previous.motion
            motion = replace(
                motion,
                distance=self._read(
                    "distance", lambda: motion.distance, old_motion.distance, issues
                ),
                arrival_time=self._read(
                    "arrival_time",
                    lambda: motion.arrival_time,
                    old_motion.arrival_time,
                    issues,
                ),
                acceleration=self._read(
                    "acceleration",
                    lambda: motion.acceleration,
                    old_motion.acceleration,
                    issues,
                ),
            )
            at = self.clock.now()
            state = self.store.publish_observations(
                DrivingObservations(
                    direction=direction,
                    speed=speed,
                    signal=signal,
                    timing=timing,
                    motion=motion,
                ),
                at,
                tuple(issues),
            )
            record_evidence(
                self.store,
                self.evidence,
                EvidenceRecord(
                    operation="collect",
                    recorded_at=at,
                    snapshot=state,
                    issues=tuple(issues),
                ),
            )
            return self.store.snapshot()
