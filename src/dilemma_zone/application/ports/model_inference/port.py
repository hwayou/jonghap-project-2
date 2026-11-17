"""공유 입력을 이용한 모델 추론 포트."""

from typing import Protocol

from dilemma_zone.application.ports.model_inference.dto import ModelInput, ModelResult


class ModelInferencePort(Protocol):
    """UC-01B passes shared immutable inputs to each configured model.

    Results must identify the model, version, input sequence, frame and input time.
    On return or exception the adapter must no longer use the input. The adapter
    never accesses the application's buffer or DrivingState directly.
    """

    def infer(self, model_input: ModelInput) -> ModelResult: ...
