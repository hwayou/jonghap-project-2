"""UC-01B: share one selected input, collect model outputs, then release inputs."""

from collections.abc import Mapping

from dilemma_zone.application.contracts import (
    DrivingState,
    EvidenceRecord,
    Issue,
    ModelInput,
    ModelResult,
    MotionObservations,
    Observation,
    PerceptionObservations,
)
from dilemma_zone.application.inference_input_buffer import InferenceInputBuffer
from dilemma_zone.application.ports.inbound import InferModelsPort
from dilemma_zone.application.ports.outbound import (
    ClockPort,
    EvidencePort,
    ModelInferencePort,
)
from dilemma_zone.application.state import DrivingStateStore, record_evidence


class InferModelsService(InferModelsPort):
    """공유 입력으로 모델을 실행하고 추론 결과를 주행상태에 반영한다.

    Attributes:

        [데이터 보관]
        store:                  주행상태 및 판정결과 저장소
        inference_input_buffer: 추론에 필요한 데이터 전용 버퍼

        [데이터 조회]
        clock:                  앱의 현재 시각

        [모델 실행]
        models:                 모델 ID별 추론 실행기

        [처리 기록]
        evidence:               결과 및 실패 로그 기록기
    """

    def __init__(
        self,
        *,
        store: DrivingStateStore,
        inference_input_buffer: InferenceInputBuffer,
        clock: ClockPort,
        models: Mapping[str, ModelInferencePort],
        evidence: EvidencePort,
    ) -> None:
        if set(models) != set(inference_input_buffer.model_ids):
            raise ValueError("model ports and buffer consumers must match")
        if store.snapshot().session_id != inference_input_buffer.session_id:
            raise ValueError(
                "state and inference input buffer must use the same session"
            )
        self.store = store
        self.inference_input_buffer = inference_input_buffer
        self.clock = clock
        self.models = dict(models)
        self.evidence = evidence

    def _check(self, result: ModelResult, model_id: str, request: ModelInput) -> None:
        at = request.frame.meta.aligned_at or request.frame.meta.source_at
        if not isinstance(result, ModelResult) or (
            result.model_id != model_id
            or result.input_sequence != request.sequence
            or result.frame_id != request.frame.meta.record_id
            or result.input_at != at
            or not isinstance(result.observations, PerceptionObservations)
            or not isinstance(result.observations.motion, MotionObservations)
        ):
            raise ValueError("model result does not match the requested input")

    def _merge(
        self, results: list[ModelResult], issues: list[Issue]
    ) -> PerceptionObservations:
        def one[T](
            name: str, values: list[Observation[T] | None]
        ) -> Observation[T] | None:
            available = [v for v in values if v is not None]
            if not available:
                return None
            if any(v != available[0] for v in available[1:]):
                issues.append(Issue(code="model_observation_conflict", detail=name))
                return None
            return available[0]

        outputs = [r.observations for r in results]
        return PerceptionObservations(
            direction=one("direction", [o.direction for o in outputs]),
            signal=one("signal", [o.signal for o in outputs]),
            timing=one("timing", [o.timing for o in outputs]),
            motion=MotionObservations(
                distance=one("distance", [o.motion.distance for o in outputs]),
                arrival_time=one(
                    "arrival_time", [o.motion.arrival_time for o in outputs]
                ),
                acceleration=one(
                    "acceleration", [o.motion.acceleration for o in outputs]
                ),
            ),
        )

    def infer(self) -> DrivingState:
        with self.store.inference_lock:
            request = self.inference_input_buffer.acquire()
            if request is None:
                return self.store.snapshot()
            results: list[ModelResult] = []
            issues: list[Issue] = []
            for model_id, model in self.models.items():
                try:
                    result = model.infer(request)
                    self._check(result, model_id, request)
                    results.append(result)
                    issues.extend(result.issues)
                except Exception as exc:
                    issues.append(
                        Issue(code="model_failed", detail=f"{model_id}: {exc}")
                    )
                finally:
                    # Synchronous return/exception is the adapter's use-end boundary.
                    self.inference_input_buffer.complete(model_id, request.sequence)
            observations = self._merge(results, issues)
            now = self.clock.now()
            committed = self.store.publish_perception(
                observations, tuple(results), request.sequence, now, tuple(issues)
            )
            if not committed:
                issues.append(
                    Issue(
                        code="superseded_inference",
                        detail=f"input {request.sequence}: newer model results already published",
                    )
                )
            record_evidence(
                self.store,
                self.evidence,
                EvidenceRecord(
                    operation="infer",
                    recorded_at=now,
                    snapshot=self.store.snapshot(),
                    issues=tuple(issues),
                ),
            )
            return self.store.snapshot()
