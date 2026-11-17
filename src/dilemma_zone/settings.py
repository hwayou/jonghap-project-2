"""Typed startup settings loaded from TOML or the bundled synthetic example."""

import argparse
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from importlib.resources import files
from pathlib import Path
from typing import cast

from dilemma_zone.application.ports.common.dto import TimePoint
from dilemma_zone.application.ports.deceleration_policy.dto import DecelerationPolicy

from .application.policies import DeliveryPolicy, DilemmaParameters, ValidationPolicy


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterSettings:
    clock: str
    camera: str
    imu: str
    speed: str
    model_1: str
    model_2: str
    algorithm: str
    deceleration_policy: str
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
    """앱 실행과 유스케이스 조립에 필요한 설정을 묶는다.

    Attributes:

        [실행 설정]
        session_id: 실행 세션 ID
        clock:      시험용 시계의 초기 시각
        adapters:   역할별 어댑터 선택 설정

        [버퍼 설정]
        buffer:     보관 용량·동시 처리 한도·IMU 조회 구간

        [정책·설정]
        validation: 관측 유효성 및 복구 허용 기준
        parameters: 판정 계산에 필요한 매개변수
        deceleration_policy: 고정 감속도 어댑터에 주입할 정책과 근거
        delivery:   성공한 알림의 반복 전달 정책
    """

    session_id: str
    clock: TimePoint
    adapters: AdapterSettings
    buffer: BufferSettings
    validation: ValidationPolicy
    parameters: DilemmaParameters
    deceleration_policy: DecelerationPolicy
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
    deceleration = _section(data, "deceleration_policy")
    if "deceleration_mps2" in parameters:
        raise ValueError("move parameters.deceleration_mps2 to [deceleration_policy]")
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
            time_margin_s=_number(parameters, "time_margin_s"),
            distance_margin_m=_number(parameters, "distance_margin_m"),
        ),
        deceleration_policy=DecelerationPolicy(
            version=_string(deceleration, "version"),
            source=_string(deceleration, "source"),
            applicability=_string(deceleration, "applicability"),
            deceleration_mps2=_number(deceleration, "deceleration_mps2"),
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
