"""UC-01A: acquisition never waits for a model or changes perception state."""

from dilemma_zone.application.contracts import (
    DrivingState,
    EvidenceRecord,
    Issue,
    Observation,
    SensorInputs,
)
from dilemma_zone.application.input_buffer import InputBuffer
from dilemma_zone.application.ports.inbound import CollectHardwarePort
from dilemma_zone.application.ports.outbound import (
    ClockPort,
    EvidencePort,
    ReadSensorInputsPort,
    ReadSpeedObservationPort,
)
from dilemma_zone.application.state import DrivingStateStore, record_evidence


class CollectHardwareService(CollectHardwarePort):
    def __init__(
        self,
        *,
        store: DrivingStateStore,
        buffer: InputBuffer,
        clock: ClockPort,
        inputs: ReadSensorInputsPort,
        speed: ReadSpeedObservationPort,
        evidence: EvidencePort,
    ) -> None:
        if store.snapshot().session_id != buffer.session_id:
            raise ValueError("state and input buffer must use the same session")
        self.store = store
        self.buffer = buffer
        self.clock = clock
        self.inputs = inputs
        self.speed = speed
        self.evidence = evidence

    def _read_speed(
        self, previous: Observation[float] | None, issues: list[Issue]
    ) -> Observation[float] | None:
        try:
            current = self.speed.read_speed()
            if current is None:
                return previous
            if not isinstance(current, Observation):
                raise ValueError("speed provider returned an invalid observation")
            if current.meta.session_id != self.buffer.session_id:
                issues.append(Issue(code="session_mismatch", detail="speed"))
                return None
            if previous is not None:
                old = previous.meta.aligned_at or previous.meta.source_at
                new = current.meta.aligned_at or current.meta.source_at
                if old.clock_id == new.clock_id and new.ns < old.ns:
                    issues.append(Issue(code="out_of_order", detail="speed"))
                    return previous
            return current
        except Exception as exc:
            issues.append(Issue(code="collection_failed", detail=f"speed: {exc}"))
            return None

    def collect(self) -> DrivingState:
        with self.store.collection_lock:
            previous = self.store.snapshot().hardware
            issues: list[Issue] = []
            try:
                inputs = self.inputs.read_inputs()
                if not isinstance(inputs, SensorInputs):
                    raise ValueError("input provider returned an invalid batch")
            except Exception as exc:
                issues.append(Issue(code="collection_failed", detail=f"inputs: {exc}"))
                inputs = SensorInputs()
            speed = self._read_speed(previous.speed, issues)
            now = self.clock.now()
            issues.extend(self.buffer.append(inputs, now))
            state = self.store.publish_hardware(
                speed, self.buffer.latest_imu(), now, tuple(issues)
            )
            record_evidence(
                self.store,
                self.evidence,
                EvidenceRecord(
                    operation="collect",
                    recorded_at=now,
                    snapshot=state,
                    issues=tuple(issues),
                ),
            )
            return self.store.snapshot()
