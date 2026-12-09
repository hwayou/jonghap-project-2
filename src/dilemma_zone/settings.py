"""TOML에서 앱 실행 설정을 읽는다."""

import argparse
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import cast

from dilemma_zone.application.ports.common.dto import TimePoint

from .application.policies import DeliveryPolicy, DilemmaParameters, ValidationPolicy

DEFAULT_CONFIG_PATH = Path("config.toml")
DEFAULT_VIDEO_OUTPUT_ADAPTER = "dilemma_zone.adapters.outbound.frame_probe:FrameProbe"
MODEL_ROLES = ("traffic", "stopline")
LEGACY_ADAPTER_ROLES = {
    "traffic": "model_1",
    "stopline": "model_2",
    "deceleration": "deceleration_policy",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterSettings:
    clock: str
    camera: str
    speed: str
    traffic: str
    stopline: str
    algorithm: str
    deceleration: str
    notification: str
    output: str
    evidence: str


@dataclass(frozen=True, slots=True, kw_only=True)
class BufferSettings:
    max_frames: int
    max_in_flight: int


class ViewMode(StrEnum):
    NONE = "none"
    WINDOW = "window"
    DISPLAY = "display"


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewSettings:
    mode: ViewMode = ViewMode.NONE
    display_index: int = 0
    backend: str = "sdl"

    def __post_init__(self) -> None:
        if self.backend not in {"sdl", "kms"}:
            raise ValueError("view.backend must be sdl or kms")
        if self.backend == "kms" and self.mode != ViewMode.DISPLAY:
            raise ValueError("view.backend=kms requires display mode")
        if type(self.display_index) is not int or self.display_index < 0:
            raise ValueError("view.display_index must be a nonnegative integer")


@dataclass(frozen=True, slots=True, kw_only=True)
class SignalTargetSettings:
    """모든 카메라 입력의 직진 신호 선택 영역과 추적 유지 시간."""

    signal_roi: tuple[float, ...] = (0.48, 0.24, 0.53, 0.50)
    signal_hold_s: float = 0.4
    signal_reacquire_grace_s: float = 0.4
    hmm_memory_s: float = 0.60
    hmm_observation_accuracy: float = 0.90
    hmm_switch_probability: float = 0.70

    def __post_init__(self) -> None:
        x0, y0, x1, y1 = self.signal_roi
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("signal_roi requires ordered, normalized coordinates")
        if not isfinite(self.signal_hold_s) or self.signal_hold_s <= 0:
            raise ValueError("signal_hold_s must be finite and positive")
        if not isfinite(self.signal_reacquire_grace_s) or self.signal_reacquire_grace_s < 0:
            raise ValueError("signal_reacquire_grace_s must be finite and nonnegative")
        if not isfinite(self.hmm_memory_s) or self.hmm_memory_s <= 0:
            raise ValueError("hmm_memory_s must be finite and positive")
        if not 1 / 3 < self.hmm_observation_accuracy < 1:
            raise ValueError("hmm_observation_accuracy must be between 1/3 and 1 (exclusive)")
        if not 0.5 < self.hmm_switch_probability < 1:
            raise ValueError("hmm_switch_probability must be between 0.5 and 1 (exclusive)")


@dataclass(frozen=True, slots=True, kw_only=True)
class ReplayApproach:
    """평면 도로에서 쓰는 투영값과 황색 지속시간 가정."""

    lane_x: tuple[float, ...] = (0.42, 0.60)
    horizon_y: float = 0.546
    height_times_focal_m_px: float = 1750.0
    front_offset_m: float = 1.3
    yellow_duration_s: float = 3.0
    max_skew_ns: int
    max_speed_skew_ns: int | None = None

    def __post_init__(self) -> None:
        left, right = self.lane_x
        if not 0 <= left < right <= 1:
            raise ValueError("lane_x requires ordered, normalized coordinates")
        if not (
            0 < self.horizon_y < 1
            and self.front_offset_m >= 0
            and all(
                isfinite(v) and v > 0
                for v in (
                    self.height_times_focal_m_px,
                    self.yellow_duration_s,
                )
            )
            and isfinite(self.front_offset_m)
        ):
            raise ValueError("invalid replay approach geometry or timing")


@dataclass(frozen=True, slots=True, kw_only=True)
class LaunchSettings:
    background: bool = False
    fps: float | None = None
    sync: bool = False
    stats: bool | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class LoggingSettings:
    enabled: bool = True
    road_test: bool = False
    full_imu: bool = False
    path: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """한 세션에서 사용할 어댑터, 입력 버퍼의 한도, 판정과 알림 정책을 묶는다."""

    session_id: str
    clock: TimePoint
    adapters: AdapterSettings
    buffer: BufferSettings
    validation: ValidationPolicy
    parameters: DilemmaParameters
    delivery: DeliveryPolicy
    replay_approach: ReplayApproach | None = None
    live_approach: ReplayApproach | None = None
    signal_target: SignalTargetSettings = field(default_factory=SignalTargetSettings)
    view: ViewSettings = field(default_factory=ViewSettings)
    run: LaunchSettings = field(default_factory=LaunchSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    inference_worker_nice: int | None = None
    cpu_quota_percent: int | None = None
    speed_inference_min_interval_ms: int = 0
    config_dir: Path = field(default_factory=Path.cwd)
    adapter_options: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    model_paths: Mapping[str, Path] = field(default_factory=dict)
    video_output: str = DEFAULT_VIDEO_OUTPUT_ADAPTER


def _section(data: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = data[name]
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError(f"{name} must be a TOML table")
    return cast(dict[str, object], value)


def _normalize_adapter_roles(values: Mapping[str, object]) -> Mapping[str, object]:
    normalized = dict(values)
    for role, legacy in (LEGACY_ADAPTER_ROLES | {"speed": "speed_estimator"}).items():
        if legacy in normalized:
            if role in normalized:
                raise ValueError(f"use only {role!r} for the {legacy!r} role")
            normalized[role] = normalized.pop(legacy)
    return normalized


def _string(data: Mapping[str, object], name: str) -> str:
    value = data[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _integer(data: Mapping[str, object], name: str) -> int:
    value = data[name]
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _boolean(data: Mapping[str, object], name: str) -> bool:
    value = data[name]
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _number(
    data: Mapping[str, object], name: str, default: float | None = None
) -> float:
    value = data[name] if default is None else data.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def _coordinates(
    data: Mapping[str, object], name: str, default: tuple[float, ...]
) -> tuple[float, ...]:
    if name not in data:
        return default
    values = data[name]
    size = len(default)
    if (
        not isinstance(values, list)
        or len(values) != size
        or any(type(v) not in (float, int) for v in values)
    ):
        raise ValueError(f"{name} requires {size} numeric coordinates")
    return tuple(float(v) for v in values)


def _approach_settings(
    profile: Mapping[str, object], max_skew_ns: int, max_speed_skew_ns: int | None
) -> ReplayApproach:
    defaults = ReplayApproach(max_skew_ns=max_skew_ns)
    return ReplayApproach(
        lane_x=_coordinates(profile, "lane_x", defaults.lane_x),
        horizon_y=_number(profile, "horizon_y", defaults.horizon_y),
        height_times_focal_m_px=_number(
            profile, "height_times_focal_m_px", defaults.height_times_focal_m_px
        ),
        front_offset_m=_number(profile, "front_offset_m", defaults.front_offset_m),
        yellow_duration_s=_number(profile, "yellow_duration_s", defaults.yellow_duration_s),
        max_skew_ns=max_skew_ns,
        max_speed_skew_ns=max_speed_skew_ns,
    )


def read_settings(path: Path | None = None) -> Settings:
    """지정한 TOML 파일을 읽는다. 경로를 생략하면 현재 디렉터리의 config.toml을 읽는다."""
    config_path = DEFAULT_CONFIG_PATH if path is None else path
    data: Mapping[str, object] = tomllib.loads(config_path.read_text(encoding="utf-8"))
    app = _section(data, "application")
    run = _section(data, "run") if "run" in data else {}
    logging = _section(data, "logging") if "logging" in data else {}
    fps = _number(run, "fps") if "fps" in run else None
    if fps is not None and (not isfinite(fps) or fps <= 0):
        raise ValueError("run.fps must be finite and positive")
    view = _section(data, "view") if "view" in data else {}
    clock = _section(data, "clock")
    adapters = _normalize_adapter_roles(_section(data, "adapters"))
    buffer = _section(data, "buffer")
    validation = _section(data, "validation")
    max_skew_ns = _integer(validation, "max_skew_ns")
    max_speed_skew_ns = (
        _integer(validation, "max_speed_skew_ns") if "max_speed_skew_ns" in validation else None
    )
    profile = _section(data, "replay_approach") if "replay_approach" in data else {}
    # 이전 설정의 신호 선택 값도 새 공통 설정으로 읽는다.
    target = dict(profile)
    if "signal_target" in data:
        target.update(_section(data, "signal_target"))
    default_target = SignalTargetSettings()
    signal_target = SignalTargetSettings(
        signal_roi=_coordinates(target, "signal_roi", default_target.signal_roi),
        signal_hold_s=_number(target, "signal_hold_s", default_target.signal_hold_s),
        signal_reacquire_grace_s=_number(target, "signal_reacquire_grace_s", default_target.signal_reacquire_grace_s),
        hmm_memory_s=_number(target, "hmm_memory_s", default_target.hmm_memory_s),
        hmm_observation_accuracy=_number(target, "hmm_observation_accuracy", default_target.hmm_observation_accuracy),
        hmm_switch_probability=_number(target, "hmm_switch_probability", default_target.hmm_switch_probability),
    )
    approach = _approach_settings(profile, max_skew_ns, max_speed_skew_ns)
    live_approach = (
        _approach_settings(_section(data, "live_approach"), max_skew_ns, max_speed_skew_ns)
        if "live_approach" in data
        else None
    )
    parameters = _section(data, "parameters")
    if "deceleration_policy" in data or "deceleration_mps2" in parameters:
        raise ValueError(
            "the selected deceleration adapter supplies the deceleration value"
        )
    delivery = _section(data, "delivery")
    adapter_options = (
        _normalize_adapter_roles(_section(data, "adapter_options"))
        if "adapter_options" in data
        else {}
    )
    known_roles = {f.name for f in fields(AdapterSettings)} | {"video_output"}
    unknown_roles = adapter_options.keys() - known_roles
    if unknown_roles:
        raise ValueError(f"unsupported adapter_options roles: {sorted(unknown_roles)}")
    models = _section(data, "models") if "models" in data else {}
    unknown_models = models.keys() - {*MODEL_ROLES, "speed"}
    if unknown_models:
        raise ValueError(f"unsupported models: {sorted(unknown_models)}")
    model_paths = {}
    for name, value in models.items():
        if name == "speed" and isinstance(value, str) and not value.strip():
            continue
        model_paths[name] = Path(_string(models, name)).expanduser()
    interval = (
        _integer(delivery, "repeat_interval_ns")
        if "repeat_interval_ns" in delivery
        else None
    )
    nice = (
        _integer(app, "inference_worker_nice")
        if "inference_worker_nice" in app
        else None
    )
    if nice is not None and not 0 <= nice <= 19:
        raise ValueError("application.inference_worker_nice must be between 0 and 19")
    quota = _integer(app, "cpu_quota_percent") if "cpu_quota_percent" in app else None
    if quota is not None and not 1 <= quota <= 100:
        raise ValueError("application.cpu_quota_percent must be between 1 and 100")
    interval_key = "speed_inference_min_interval_ms"
    speed_interval = _integer(app, interval_key) if interval_key in app else 0
    if speed_interval < 0:
        raise ValueError("application.speed_inference_min_interval_ms must be nonnegative")
    return Settings(
        run=LaunchSettings(
            background=_boolean(run, "background") if "background" in run else False,
            fps=fps, sync=_boolean(run, "sync") if "sync" in run else False,
            stats=_boolean(run, "stats") if "stats" in run else None,
        ),
        logging=LoggingSettings(
            enabled=_boolean(logging, "enabled") if "enabled" in logging else True,
            road_test=_boolean(logging, "road_test") if "road_test" in logging else False,
            full_imu=_boolean(logging, "full_imu") if "full_imu" in logging else False,
            path=_string(logging, "path") if "path" in logging else None,
        ),
        speed_inference_min_interval_ms=speed_interval,
        cpu_quota_percent=quota,
        video_output=_string(adapters, "video_output")
        if "video_output" in adapters
        else DEFAULT_VIDEO_OUTPUT_ADAPTER,
        signal_target=signal_target,
        replay_approach=approach,
        live_approach=live_approach,
        view=ViewSettings(
            backend=_string(view, "backend") if "backend" in view else "sdl",
            mode=ViewMode(_string(view, "mode")) if "mode" in view else ViewMode.NONE,
            display_index=_integer(view, "display_index")
            if "display_index" in view
            else 0,
        ),
        session_id=_string(app, "session_id"),
        inference_worker_nice=nice,
        clock=TimePoint(clock_id=_string(clock, "id"), ns=_integer(clock, "ns")),
        adapters=AdapterSettings(
            **{
                f.name: _string(adapters, f.name)
                for f in fields(AdapterSettings)
            },
        ),
        buffer=BufferSettings(
            **{f.name: _integer(buffer, f.name) for f in fields(BufferSettings)}
        ),
        validation=ValidationPolicy(
            max_age_ns=_integer(validation, "max_age_ns"),
            max_skew_ns=max_skew_ns,
            max_speed_skew_ns=max_speed_skew_ns,
            recovery_window_ns=_integer(validation, "recovery_window_ns"),
            require_arrival_time=_boolean(validation, "require_arrival_time"),
            require_acceleration=_boolean(validation, "require_acceleration"),
        ),
        parameters=DilemmaParameters(
            version=_string(parameters, "version"),
            source=_string(parameters, "source"),
            reaction_time_s=_number(parameters, "reaction_time_s"),
            time_margin_s=_number(parameters, "time_margin_s"),
            distance_margin_m=_number(parameters, "distance_margin_m"),
        ),
        delivery=DeliveryPolicy(repeat_interval_ns=interval),
        config_dir=config_path.resolve().parent,
        adapter_options={
            role: _section(adapter_options, role) for role in adapter_options
        },
        model_paths=model_paths,
    )


def load_settings(argv: Sequence[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(
        description="Run one configured application cycle."
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="TOML settings (default: config.toml)",
    )
    arguments = parser.parse_args(argv)
    try:
        return read_settings(arguments.config)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"invalid configuration: {exc}")
