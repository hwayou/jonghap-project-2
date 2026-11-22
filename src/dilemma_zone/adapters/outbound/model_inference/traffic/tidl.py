"""TIDL로 추론하는 신호등 검출 어댑터."""

from dilemma_zone.adapter_plugins import AdapterContext

from .onnx import TrafficModelAdapter


def build(context: AdapterContext) -> TrafficModelAdapter:
    return TrafficModelAdapter(context, backend="tidl")
