"""TOML에서 앱 실행 설정을 읽는다."""

import argparse
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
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
    imu: str | None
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
    max_imu_samples: int
    max_in_flight: int
    imu_window_ns: int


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
    imu_enabled: bool = True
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
    for role, legacy in LEGACY_ADAPTER_ROLES.items():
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


def _number(data: Mapping[str, object], name: str) -> float:
    value = data[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def read_settings(path: Path | None = None) -> Settings:
    """지정한 TOML 파일을 읽는다. 경로를 생략하면 현재 디렉터리의 config.toml을 읽는다."""
    config_path = DEFAULT_CONFIG_PATH if path is None else path
    data: Mapping[str, object] = tomllib.loads(config_path.read_text(encoding="utf-8"))
    app = _section(data, "application")
    clock = _section(data, "clock")
    adapters = _normalize_adapter_roles(_section(data, "adapters"))
    buffer = _section(data, "buffer")
    validation = _section(data, "validation")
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
    model_paths = _section(data, "models") if "models" in data else {}
    unknown_models = model_paths.keys() - {*MODEL_ROLES, "speed"}
    if unknown_models:
        raise ValueError(f"unsupported models: {sorted(unknown_models)}")
    interval = (
        _integer(delivery, "repeat_interval_ns")
        if "repeat_interval_ns" in delivery
        else None
    )
    imu_enabled = _boolean(app, "imu_enabled") if "imu_enabled" in app else True
    return Settings(
        session_id=_string(app, "session_id"),
        imu_enabled=imu_enabled,
        clock=TimePoint(clock_id=_string(clock, "id"), ns=_integer(clock, "ns")),
        adapters=AdapterSettings(
            imu=_string(adapters, "imu") if imu_enabled or "imu" in adapters else None,
            **{
                f.name: _string(adapters, f.name)
                for f in fields(AdapterSettings)
                if f.name != "imu"
            },
        ),
        buffer=BufferSettings(
            **{f.name: _integer(buffer, f.name) for f in fields(BufferSettings)}
        ),
        validation=ValidationPolicy(
            max_age_ns=_integer(validation, "max_age_ns"),
            max_skew_ns=_integer(validation, "max_skew_ns"),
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
        model_paths={
            name: Path(_string(model_paths, name)).expanduser() for name in model_paths
        },
        video_output=(
            _string(adapters, "video_output")
            if "video_output" in adapters
            else DEFAULT_VIDEO_OUTPUT_ADAPTER
        ),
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
