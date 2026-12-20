"""시작 설정에 따라 각 포트의 어댑터를 선택한다."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TextIO, cast

from dilemma_zone.application.ports.camera.port import ReadCameraFramesPort
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import TimePoint
from dilemma_zone.application.ports.deceleration.port import (
    ReadDecelerationValuePort,
)
from dilemma_zone.application.ports.dilemma_zone_conditions.port import (
    CalculateDilemmaZoneConditionsPort,
)
from dilemma_zone.application.ports.evidence.port import EvidencePort
from dilemma_zone.application.ports.model_inference.port import ModelInferencePort
from dilemma_zone.application.ports.notification.port import NotificationPort
from dilemma_zone.application.ports.output.port import OutputPort
from dilemma_zone.application.ports.speed.port import ReadSpeedObservationPort
from dilemma_zone.application.ports.video_output.port import VideoSink

from .adapter_plugins import AdapterContext, FrameInput, load_adapter_factory
from .adapters.outbound.camera import video_file
from .adapters.outbound.clock._replay import ReplayFrameClock
from .adapters.outbound.evidence.none import DiscardEvidence
from .adapters.outbound.speed._window import WindowModel, WindowSpeedReader
from .adapters.outbound.video_output import probe
from .adapters.outbound.view.frame_probe import FrameProbe
from .settings import MODEL_ROLES, ReplayApproach, Settings

PORT_METHODS = {
    "clock": "now",
    "camera": "read_frames",
    "speed": "read_speed",
    "traffic": "infer",
    "stopline": "infer",
    "algorithm": "calculate",
    "deceleration": "read_deceleration_value",
    "notification": "notify",
    "output": "output",
    "evidence": "record",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterBindings:
    """한 세션의 유스케이스가 사용할 어댑터를 역할별로 묶는다.

    models의 키는 버퍼에 등록하고 추론 결과에서 확인할 모델 ID다.
    """

    clock: ClockPort
    camera: ReadCameraFramesPort
    speed: ReadSpeedObservationPort
    models: Mapping[str, ModelInferencePort]
    algorithm: CalculateDilemmaZoneConditionsPort
    deceleration: ReadDecelerationValuePort
    notification: NotificationPort
    output: OutputPort
    evidence: EvidencePort
    frame_input: FrameInput | None = None


@dataclass(frozen=True, slots=True)
class _ConfiguredStartClock:
    initial_time: TimePoint

    def now(self) -> TimePoint:
        return self.initial_time


def build_adapters(
    settings: Settings,
    *,
    resources: ExitStack | None = None,
    sync: bool = False,
    road_test: bool | None = None,
    full_imu: bool = False,
    config_path: Path | None = None,
) -> AdapterBindings:
    """실행 모드에 맞는 어댑터를 조립한다. sync 파일 재생 세션은 영상 시계를 공유한다."""
    selected = settings.adapters
    camera_path = selected.camera if video_file.is_video_path(selected.camera) else None
    camera_factory = (
        video_file.build
        if camera_path is not None
        else load_adapter_factory(
            "camera", selected.camera, config_dir=settings.config_dir
        )
    )
    file_input = camera_factory is video_file.build
    if settings.logging.enabled and road_test and file_input:
        raise ValueError("--road-test requires a live camera")
    if road_test is None:
        road_test = settings.logging.road_test and not file_input
    full_imu = full_imu or settings.logging.full_imu
    approach = settings.live_approach
    if file_input:
        approach = settings.replay_approach or ReplayApproach(
            max_skew_ns=settings.validation.max_skew_ns,
            max_speed_skew_ns=settings.validation.max_speed_skew_ns,
        )
    clock: ClockPort = _ConfiguredStartClock(settings.clock)

    def build(
        role: str,
        adapter_id: str,
        factory: Callable[[AdapterContext], object] | None = None,
    ) -> object:
        if factory is None:
            factory = load_adapter_factory(
                role, adapter_id, config_dir=settings.config_dir
            )
        if resources is None:
            raise ValueError(f"{role} adapter requires a session resource stack")
        options = dict(settings.adapter_options.get(role, {}))
        if role == "evidence" and settings.logging.path is not None:
            options["path"] = settings.logging.path
        if role == "camera" and camera_path is not None:
            options["path"] = camera_path
        model_path = settings.model_paths.get(role)
        if model_path is not None:
            options["model_path"] = str(settings.config_dir / model_path)
        elif role == "speed":
            options.pop("model_path", None)
        context = AdapterContext(
            session_id=settings.session_id,
            clock=clock,
            config_dir=settings.config_dir,
            options=options,
            resources=resources,
            model_id=role if role in MODEL_ROLES or model_path is not None else None,
            signal_target=settings.signal_target,
            replay_approach=approach if role in MODEL_ROLES else None,
            open_accelerometer=getattr(camera, "open_accelerometer", None)
            if role == "speed" else None,
        )
        adapter = factory(context)
        # Accept older external window predictors at the plugin boundary.
        if role == "speed" and not callable(getattr(adapter, "read_speed", None)) and isinstance(adapter, WindowModel):
            adapter = WindowSpeedReader(adapter, context)
        method = PORT_METHODS[role]
        if not callable(getattr(adapter, method, None)):
            raise TypeError(f"adapter {role}.{adapter_id} must implement {method}()")
        return adapter

    if file_input and sync:
        clock = ReplayFrameClock(settings.session_id)
    else:
        clock = cast(ClockPort, build("clock", selected.clock))
    camera = cast(
        ReadCameraFramesPort, build("camera", selected.camera, camera_factory)
    )

    speed = cast(ReadSpeedObservationPort, build("speed", selected.speed))
    frame_input = None
    if isinstance(speed, WindowSpeedReader):
        assert resources is not None
        speed.connect(resources, settings.speed_inference_min_interval_ms * 1_000_000,
                      settings.inference_worker_nice)
        frame_input = speed.frames

    bindings = AdapterBindings(
        clock=clock,
        camera=camera,
        speed=speed,
        frame_input=frame_input,
        models={
            role: cast(ModelInferencePort, build(role, getattr(selected, role)))
            for role in MODEL_ROLES
        },
        algorithm=cast(
            CalculateDilemmaZoneConditionsPort, build("algorithm", selected.algorithm)
        ),
        deceleration=cast(
            ReadDecelerationValuePort, build("deceleration", selected.deceleration)
        ),
        notification=cast(
            NotificationPort, build("notification", selected.notification)
        ),
        output=cast(OutputPort, build("output", selected.output)),
        evidence=cast(EvidencePort, build("evidence", selected.evidence))
        if settings.logging.enabled else DiscardEvidence(),
    )
    from .adapters.outbound.evidence.drive_log import DriveLog
    from .adapters.outbound.speed.imu_only import InertialSpeed

    if isinstance(bindings.evidence, DriveLog):
        assert resources is not None
        recorder = bindings.evidence
        mode = "replay" if file_input else "road_test" if road_test else "live_check"
        active_models = {k: v for k, v in settings.model_paths.items() if k != "speed"}
        if isinstance(speed, WindowSpeedReader) and speed.model_path is not None:
            active_models["speed"] = speed.model_path
        recorder.start(
            replace(settings, model_paths=active_models),
            config_path or settings.config_dir / settings.config_name,
            mode, full_imu, resources,
        )
        if isinstance(bindings.speed, InertialSpeed):
            recorder.gap_ms = bindings.speed.max_gap_ns / 1e6
            bindings.speed.log_samples = recorder.imu_batch
    elif settings.logging.enabled and (road_test or full_imu):
        raise ValueError("select drive_log evidence to record a driving test")
    return bindings


def build_video_output(
    settings: Settings,
    clock: ClockPort,
    resources: ExitStack,
    *,
    log: TextIO,
    snapshots: Path | None = None,
    quiet_frames: bool = False,
) -> FrameProbe:
    """공유 상태의 프레임을 설정한 출력 장치에 전달하고 출력 횟수를 센다."""
    factory = load_adapter_factory(
        "video_output", settings.video_output, config_dir=settings.config_dir
    )
    if factory is probe.build:
        return FrameProbe(log, snapshots, quiet=quiet_frames and snapshots is None)
    if snapshots is not None:
        raise ValueError("--snapshots requires the FrameProbe video output adapter")
    sink = factory(
        AdapterContext(
            session_id=settings.session_id,
            clock=clock,
            config_dir=settings.config_dir,
            options=settings.adapter_options.get("video_output", {}),
            resources=resources,
        )
    )
    if not callable(getattr(sink, "write_frame", None)):
        raise TypeError(
            f"adapter video_output.{settings.video_output} must implement write_frame()"
        )
    return FrameProbe(log, sink=cast(VideoSink, sink))
