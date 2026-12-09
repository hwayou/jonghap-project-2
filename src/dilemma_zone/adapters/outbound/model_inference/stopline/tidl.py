"""TIDL로 추론하는 정지선·횡단보도 분할 어댑터."""

from dilemma_zone.adapter_plugins import AdapterContext

from .onnx import StopLineModelAdapter


def build(context: AdapterContext) -> StopLineModelAdapter:
    return StopLineModelAdapter(context, backend="tidl")
