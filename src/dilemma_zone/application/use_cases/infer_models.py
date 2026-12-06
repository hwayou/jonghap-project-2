"""UC-01B: share one selected input, collect model outputs, then release inputs."""

from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace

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
from dilemma_zone.application.run_stats import RunStats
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
        stats: RunStats | None = None,
        configure_worker: Callable[[], None] | None = None,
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
        self.stats = stats
        self.configure_worker = configure_worker

    def infer(self) -> DrivingState:
        with self.open_workers() as submit:
            return submit().result()

    @contextmanager
    def open_workers(
        self, after_inference: Callable[[], None] | None = None
    ) -> Iterator[Callable[[], Future[DrivingState]]]:
        """어댑터마다 한 워커를 재사용하고 결과는 입력 순서대로 반영한다."""
        with self.store.inference_lock, ExitStack() as stack:
            workers = {
                model_id: stack.enter_context(
                    ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix=model_id,
                        initializer=self.configure_worker,
                    )
                )
                for model_id in self.models
            }
            publisher = stack.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="perception")
            )

            def submit() -> Future[DrivingState]:
                request = self.inference_input_buffer.acquire()
                calls = []
                if request is not None:
                    request = replace(request, speed=self.store.snapshot().speed)
                    for model_id, worker in workers.items():
                        calls.append(worker.submit(self._run_model, model_id, request))

                return publisher.submit(
                    self._publish_batch, request, calls, after_inference
                )

            yield submit

    def _publish_batch(
        self,
        request: ModelInput | None,
        calls: list[Future[ModelResult | Issue]],
        after_inference: Callable[[], None] | None,
    ) -> DrivingState:
        if request is not None:
            results = []
            issues = []
            for call in calls:
                outcome = call.result()
                if isinstance(outcome, Issue):
                    issues.append(outcome)
                else:
                    results.append(outcome)
                    issues.extend(outcome.issues)
            state, at = self._update_perception_state(request, results, issues)
            self._record_inference(state, at, tuple(issues))
        if after_inference is not None:
            after_inference()
        return self.store.snapshot()

    def _run_model(self, model_id: str, request: ModelInput) -> ModelResult | Issue:
        try:
            result = self.models[model_id].infer(request)
            self._check(result, model_id, request)
            if self.stats is not None:
                self.stats.models[model_id].succeeded += 1
            return result
        except Exception as exc:
            if self.stats is not None:
                self.stats.models[model_id].failed += 1
            return Issue(code="model_failed", detail=f"{model_id}: {exc}")
        finally:
            self.inference_input_buffer.complete(model_id, request.sequence)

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
            tuple(issues),
            input_frame=model_input.frame,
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
