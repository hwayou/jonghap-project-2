"""Select the CPU or compiled temporal TIDL FlexiNet behind read_speed()."""
from dataclasses import replace

from dilemma_zone.adapter_plugins import AdapterContext

from ._flexinet import FlexiNetSpeed
from ._window import WindowSpeedReader
from .temporal_tidl import TemporalFlexiNet


def build(context: AdapterContext) -> WindowSpeedReader:
    backend = context.options.get("backend", "cpu")
    if backend not in ("cpu", "tidl"):
        raise ValueError("FlexiNet backend must be cpu or tidl")
    options = dict(context.options)
    # Both root-level configs and configs/*.toml can select this adapter without a model path.
    models = context.config_dir / "models"
    if context.config_dir.name == "configs" and not models.is_dir():
        models = context.config_dir.parent / "models"
    if backend == "tidl":
        options.setdefault("model_path", str(models / "speed/temporal/model/flexinet-stages.onnx"))
        context = replace(context, model_id="speed", options=options)
        model = TemporalFlexiNet(context, backend="tidl")
    else:
        options.setdefault("model_path", str(models / "speed/model/nuimages-l1.onnx"))
        context = replace(context, model_id="speed", options=options)
        model = FlexiNetSpeed(context)
    return WindowSpeedReader(model, context)
