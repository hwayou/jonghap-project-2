"""GStreamer kmssink로 연결된 HDMI 모니터에 앱 HUD를 표시한다."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.model_inference.port import ModelInferencePort
from dilemma_zone.settings import Settings

from .hud import SIZE
from .hud_display import HudRenderer, region_models_for


class KmsDisplay(HudRenderer):
    def __init__(
        self,
        gst: Any,
        pipeline: Any,
        source: Any,
        settings: Settings,
        clock: ClockPort,
        models: Mapping[str, ModelInferencePort],
    ) -> None:
        self.gst = gst
        self.bus = pipeline.get_bus()
        self.source = source
        super().__init__(self._push, clock, settings, region_models_for(models))

    def poll(self) -> bool:
        message = self.bus.pop_filtered(
            self.gst.MessageType.ERROR | self.gst.MessageType.EOS
        )
        if message is None:
            return True
        if message.type == self.gst.MessageType.ERROR:
            error, details = message.parse_error()
            raise OSError(f"HDMI output failed: {error.message} ({details})")
        return False

    def _push(self, image: Any) -> None:
        buffer = self.gst.Buffer.new_wrapped(image.tobytes())
        result = self.source.emit("push-buffer", buffer)
        if result != self.gst.FlowReturn.OK:
            raise OSError(f"HDMI frame submission failed: {result}")


@contextmanager
def open_kms_display(
    settings: Settings,
    clock: ClockPort,
    models: Mapping[str, ModelInferencePort],
) -> Iterator[KmsDisplay]:
    connectors = sorted(
        p
        for p in Path("/sys/class/drm").glob("card*-HDMI-A-*")
        if (p / "status").read_text().strip() == "connected"
    )
    index = settings.view.display_index
    if index >= len(connectors):
        raise ValueError(f"No connected HDMI monitor at view.display_index={index}")
    connector = connectors[index]
    card = connector.name.split("-", 1)[0]
    driver = (connector.parent / card / "device/driver").resolve(strict=True).name
    connector_id = int((connector / "connector_id").read_text())

    gi = import_module("gi")
    gi.require_version("Gst", "1.0")
    gst = import_module("gi.repository.Gst")
    gst.init(None)
    width, height = SIZE
    pipeline = gst.parse_launch(
        "appsrc name=hud is-live=true format=time do-timestamp=true "
        "max-buffers=1 max-bytes=0 leaky-type=downstream "
        f"! video/x-raw,format=BGR,width={width},height={height},framerate=0/1 "
        "! kmssink name=monitor sync=false"
    )
    sink = pipeline.get_by_name("monitor")
    sink.set_property("driver-name", driver)
    sink.set_property("connector-id", connector_id)
    display = KmsDisplay(
        gst, pipeline, pipeline.get_by_name("hud"), settings, clock, models
    )
    try:
        if pipeline.set_state(gst.State.PLAYING) == gst.StateChangeReturn.FAILURE:
            display.poll()
            raise OSError(f"Cannot open HDMI monitor {connector.name}")
        yield display
    finally:
        pipeline.set_state(gst.State.NULL)
