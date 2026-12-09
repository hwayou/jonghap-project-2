"""설정에서 선택한 어댑터 팩터리를 앱 세션에 연결한다."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, fields
from importlib import import_module
from importlib.metadata import entry_points
from importlib.util import find_spec
from os.path import relpath
from pathlib import Path
from pkgutil import iter_modules
from typing import cast

from ._adapter_files import load_file_module
from .adapters.outbound.accelerometer import ReadAccelerationsPort
from .application.ports.camera.dto import CameraFrame
from .application.ports.clock.port import ClockPort
from .settings import (
    LEGACY_ADAPTER_ROLES,
    AdapterSettings,
    ReplayApproach,
    SignalTargetSettings,
)

OUTBOUND = "dilemma_zone.adapters.outbound"
_OUTBOUND_DIR = Path(__file__).resolve().parent / "adapters" / "outbound"
_ROLE_PACKAGES = {field.name: field.name for field in fields(AdapterSettings)} | {
    "algorithm": "dilemma_zone_conditions",
    "video_output": "video_output",
    "traffic": "model_inference.traffic",
    "stopline": "model_inference.stopline",
}

# 디렉터리 개편 전 TOML에서 선택할 수 있던 내장 구현과 단축 이름.
_OLD_SELECTIONS = {
    "clock": {"monotonic": "monotonic", "monotonic_clock:MonotonicClock": "monotonic"},
    "deceleration": {
        "fixed": "fixed",
        "deceleration:FixedDecelerationAdapter": "fixed",
    },
    "algorithm": {"kinematic:KinematicConditions": "kinematic"},
    "output": {"console": "console", "console:ConsoleOutput": "console"},
    "notification": {"notification:DiscardNotifications": "discard"},
    "evidence": {
        "none": "none",
        "evidence:DiscardEvidence": "none",
        "evidence:JsonlEvidence": "jsonl",
    },
    "traffic": {
        "traffic_model:TrafficModelAdapter": "onnx",
        "model_availability:UnavailableModel": "unavailable",
    },
    "stopline": {
        "stopline_model:StopLineModelAdapter": "onnx",
        "model_availability:UnavailableModel": "unavailable",
    },
    "video_output": {"frame_probe:FrameProbe": "probe"},
    "speed": {
        "speed:build_speed": "configured",
        "speed:UnavailableSpeed": "configured",
        "flexinet_speed:FlexiNetSpeed": "configured",
    },
}


def _package_for(role: str) -> str:
    if role not in _ROLE_PACKAGES:
        raise ValueError(f"unknown adapter role: {role}")
    return f"{OUTBOUND}.{_ROLE_PACKAGES[role]}"


def _builtin_modules(package: str) -> set[str]:
    return {
        module.name
        for module in iter_modules(import_module(package).__path__)
        if not module.name.startswith("_")
    }


def available_adapters(role: str, *, config_dir: Path | None = None) -> tuple[str, ...]:
    """설정 디렉터리 기준의 내장 파일 경로와 설치된 플러그인 ID를 조회한다."""
    package = _package_for(role)
    selectors = set()
    for name in _builtin_modules(package):
        module = f"{package}.{name}"
        spec = find_spec(module)
        if (
            spec
            and spec.origin
            and spec.origin.endswith(".py")
            and Path(spec.origin).is_file()
        ):
            selectors.add(relpath(spec.origin, config_dir))
        else:
            selectors.add(module)
    roles = {role, LEGACY_ADAPTER_ROLES.get(role, role)}
    for entry in entry_points(group="dilemma_zone.adapters"):
        registered_role, separator, name = entry.name.partition(".")
        if separator and name and registered_role in roles:
            selectors.add(name)
    return tuple(sorted(selectors))


@dataclass(slots=True)
class FrameInput:
    """Session wiring for an adapter that consumes the already captured frames."""

    offer: Callable[[CameraFrame], None]
    flush: Callable[[], None]
    updated: Callable[[], None] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterContext:
    session_id: str
    clock: ClockPort
    config_dir: Path
    options: Mapping[str, object]
    resources: ExitStack
    model_id: str | None = None
    replay_approach: ReplayApproach | None = None
    signal_target: SignalTargetSettings = SignalTargetSettings()
    open_accelerometer: Callable[[], ReadAccelerationsPort] | None = None


def _resolve_factory(role: str, adapter_id: str, config_dir: Path | None) -> object:
    package = _package_for(role)
    if adapter_id.endswith(".py"):
        path = ((config_dir or Path.cwd()) / Path(adapter_id).expanduser()).resolve(
            strict=True
        )
        if not path.is_file():
            raise ValueError(f"adapter path is not a file: {path}")
        if not path.is_relative_to(_OUTBOUND_DIR):
            return getattr(load_file_module(path), "build", None)
        # 내장 모듈의 클래스와 팩터리는 앱 전체에서 같은 객체여야 한다.
        parts = path.relative_to(_OUTBOUND_DIR).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        adapter_id = f"{OUTBOUND}.{'.'.join(parts)}:build"
    old_key = adapter_id.removeprefix(f"{OUTBOUND}.")
    if ":" not in adapter_id or adapter_id.startswith(f"{OUTBOUND}."):
        replacement = _OLD_SELECTIONS.get(role, {}).get(old_key)
        if replacement is not None:
            adapter_id = f"{package}.{replacement}:build"
    module, separator, attribute = adapter_id.partition(":")
    if not separator and not module.startswith(f"{OUTBOUND}."):
        # 기존 플러그인 ID는 같은 이름의 새 모듈이 생겨도 같은 구현을 선택한다.
        name = f"{role}.{adapter_id}"
        matches = entry_points(group="dilemma_zone.adapters", name=name)
        if not matches and role in LEGACY_ADAPTER_ROLES:
            matches = entry_points(
                group="dilemma_zone.adapters",
                name=f"{LEGACY_ADAPTER_ROLES[role]}.{adapter_id}",
            )
        if len(matches) > 1:
            raise ValueError(f"duplicate adapter entry point {name!r}")
        if matches:
            return next(iter(matches)).load()
        if module.isidentifier() and module in _builtin_modules(package):
            module = f"{package}.{module}"

    if not separator:
        attribute = "build"
    if not module or not attribute.isidentifier():
        raise ValueError(f"adapter {role} must use module or module:factory format")
    if module.startswith(f"{OUTBOUND}.") and not module.startswith(f"{package}."):
        raise ValueError(f"unsupported {role} adapter {adapter_id!r}")
    try:
        implementation = import_module(module)
    except ModuleNotFoundError as exc:
        if (
            separator
            or not exc.name
            or not (module == exc.name or module.startswith(exc.name + "."))
        ):
            raise
        raise ValueError(f"unsupported {role} adapter {adapter_id!r}") from exc
    return getattr(implementation, attribute, None)


def load_adapter_factory(
    role: str, adapter_id: str, *, config_dir: Path | None = None
) -> Callable[[AdapterContext], object]:
    """Python 파일·모듈의 build, 명시한 팩터리 또는 등록된 플러그인을 선택한다."""
    factory = _resolve_factory(role, adapter_id, config_dir)
    if not callable(factory):
        attribute = adapter_id.partition(":")[2] or "build"
        raise TypeError(
            f"adapter {role} {adapter_id!r} requires a callable factory ({attribute})"
        )
    return cast(Callable[[AdapterContext], object], factory)
