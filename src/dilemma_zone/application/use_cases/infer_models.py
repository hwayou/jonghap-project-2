"""UC-01B: share one selected input, collect model outputs, then release inputs."""

from collections.abc import Mapping

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.inference_input_buffer import InferenceInputBuffer
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import (
    Issue,
    MotionObservations,
    Observation,
    TimePoint,
)
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.inbound import InferModelsPort
from dilemma_zone.application.ports.model_inference.dto import (
    ModelInput,
    ModelResult,
    PerceptionObservations,
)
from dilemma_zone.application.ports.model_inference.port import ModelInferencePort
from dilemma_zone.application.state_store import DrivingStateStore, record_evidence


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

    def infer(self) -> DrivingState:
        """버퍼 입력으로 모델을 실행하고 주행상태·처리 기록에 반영한다.

        1. 추론 입력 확보
        2. 모델 실행
        3. 추론 결과 병합·주행상태 갱신
        4. 추론 결과 로그 저장
        """
        with self.store.inference_lock:
            model_input = self.inference_input_buffer.acquire()
            if model_input is None:
                return self.store.snapshot()

            issues: list[Issue] = []
            results = self._run_models(model_input, issues)
            state, inferred_at = self._update_perception_state(
                model_input, results, issues
            )
            self._record_inference(state, inferred_at, tuple(issues))
            return self.store.snapshot()

    def _run_models(
        self, model_input: ModelInput, issues: list[Issue]
    ) -> list[ModelResult]:
        """같은 입력으로 모델을 실행·검증하고 모델별 입력 사용 완료를 통보한다."""
        results: list[ModelResult] = []
        for model_id, model in self.models.items():
            try:
                result = model.infer(model_input)
                self._check(result, model_id, model_input)
                results.append(result)
                issues.extend(result.issues)
            except Exception as exc:
                issues.append(Issue(code="model_failed", detail=f"{model_id}: {exc}"))
            finally:
                # Synchronous return/exception is the adapter's use-end boundary.
                self.inference_input_buffer.complete(model_id, model_input.sequence)
        return results

    def _update_perception_state(
        self, model_input: ModelInput, results: list[ModelResult], issues: list[Issue]
    ) -> tuple[DrivingState, TimePoint]:
        """결과를 병합·반영하고 최신 상태와 반영 시도 시각을 반환한다."""
        observations = self._merge(results, issues)
        inferred_at = self.clock.now()
        committed = self.store.publish_perception(
            observations,
            tuple(results),
            model_input.sequence,
            inferred_at,
            tuple(issues),
        )
        if not committed:
            issues.append(
                Issue(
                    code="superseded_inference",
                    detail=(
                        f"input {model_input.sequence}: "
                        "newer model results already published"
                    ),
                )
            )
        return self.store.snapshot(), inferred_at

    def _record_inference(
        self, state: DrivingState, at: TimePoint, issues: tuple[Issue, ...]
    ) -> None:
        """반영한 상태와 모델 실행·병합·상태 반영 실패 사유를 기록한다."""
        record_evidence(
            self.store,
            self.evidence,
            EvidenceRecord(
                operation="infer",
                recorded_at=at,
                snapshot=state,
                issues=issues,
            ),
        )

    def _check(
        self, result: ModelResult, model_id: str, model_input: ModelInput
    ) -> None:
        at = model_input.frame.meta.aligned_at or model_input.frame.meta.source_at
        if not isinstance(result, ModelResult) or (
            result.model_id != model_id
            or result.input_sequence != model_input.sequence
            or result.frame_id != model_input.frame.meta.record_id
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
