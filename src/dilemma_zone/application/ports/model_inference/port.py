"""공유 입력을 이용한 모델 추론 포트."""

from typing import Protocol, runtime_checkable

from dilemma_zone.application.ports.model_inference.dto import ModelInput, ModelResult


@runtime_checkable
class InputRegionProvider(Protocol):
    """원본 픽셀 단위의 입력 영역을 반환한다. 우측과 하단 경계는 제외한다."""

    def input_region(self, width: int, height: int) -> tuple[int, int, int, int]: ...


class ModelInferencePort(Protocol):
    """모든 모델이 공유하는 불변 입력 하나로 추론한다.

    결과에는 모델 ID·버전과 입력의 순번·프레임 ID·촬영 시각을 담는다.
    어댑터는 전달받은 입력만 사용하며 앱의 버퍼와 주행상태에 직접 접근하지 않는다.
    정상 반환하거나 예외를 일으키기 전에 입력 사용을 마쳐야 한다.
    """

    def infer(self, model_input: ModelInput) -> ModelResult: ...
