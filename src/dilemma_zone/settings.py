"""Typed startup settings loaded from TOML or the bundled synthetic example."""

import argparse
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from importlib.resources import files
from pathlib import Path
from typing import cast

from .application.contracts import (
    DeliveryPolicy,
    DilemmaParameters,
    TimePoint,
    ValidationPolicy,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterSettings:
    clock: str
    inputs: str
    speed: str
    model_1: str
    model_2: str
    algorithm: str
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
    session_id: str
    clock: TimePoint
    adapters: AdapterSettings
    buffer: BufferSettings
    validation: ValidationPolicy
    parameters: DilemmaParameters
    delivery: DeliveryPolicy


def _section(data: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = data[name]
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError(f"{name} must be a TOML table")
    return cast(dict[str, object], value)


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
    text = (
        path.read_text(encoding="utf-8")
        if path is not None
        else files("dilemma_zone").joinpath("default.toml").read_text(encoding="utf-8")
    )
    data: Mapping[str, object] = tomllib.loads(text)
    app = _section(data, "application")
    clock = _section(data, "clock")
    adapters = _section(data, "adapters")
    buffer = _section(data, "buffer")
    validation = _section(data, "validation")
    parameters = _section(data, "parameters")
    delivery = _section(data, "delivery")
    interval = (
        _integer(delivery, "repeat_interval_ns")
        if "repeat_interval_ns" in delivery
        else None
    )
    return Settings(
        session_id=_string(app, "session_id"),
        clock=TimePoint(clock_id=_string(clock, "id"), ns=_integer(clock, "ns")),
        adapters=AdapterSettings(
            **{f.name: _string(adapters, f.name) for f in fields(AdapterSettings)}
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
            deceleration_mps2=_number(parameters, "deceleration_mps2"),
            time_margin_s=_number(parameters, "time_margin_s"),
            distance_margin_m=_number(parameters, "distance_margin_m"),
        ),
        delivery=DeliveryPolicy(repeat_interval_ns=interval),
    )


def load_settings(argv: Sequence[str] | None = None) -> Settings:
    parser = argparse.ArgumentParser(
        description="Run one configured application cycle."
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="TOML settings; defaults to the bundled synthetic example",
    )
    arguments = parser.parse_args(argv)
    try:
        return read_settings(arguments.config)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"invalid configuration: {exc}")
