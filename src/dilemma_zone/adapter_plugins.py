"""외부 어댑터 팩터리를 앱 세션에 연결한다."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import entry_points
from pathlib import Path
from typing import cast

from .application.ports.clock.port import ClockPort
from .settings import LEGACY_ADAPTER_ROLES


@dataclass(frozen=True, slots=True, kw_only=True)
class AdapterContext:
    session_id: str
    clock: ClockPort
    config_dir: Path
    options: Mapping[str, object]
    resources: ExitStack
    model_id: str | None = None


def load_adapter_factory(
    role: str, adapter_id: str
) -> Callable[[AdapterContext], object]:
    """모듈:팩터리 경로나 등록 ID에 해당하는 팩터리를 반환한다."""
    module, separator, attribute = adapter_id.partition(":")
    if separator:
        if not module or not attribute.isidentifier():
            raise ValueError(f"adapter {role} must use module:factory format")
        factory = getattr(import_module(module), attribute, None)
    else:
        name = f"{role}.{adapter_id}"
        matches = entry_points(group="dilemma_zone.adapters", name=name)
        if not matches and role in LEGACY_ADAPTER_ROLES:
            matches = entry_points(
                group="dilemma_zone.adapters",
                name=f"{LEGACY_ADAPTER_ROLES[role]}.{adapter_id}",
            )
        if not matches:
            raise ValueError(f"unsupported {role} adapter {adapter_id!r}: install {name!r}")
        if len(matches) != 1:
            raise ValueError(f"duplicate adapter entry point {name!r}")
        factory = next(iter(matches)).load()
    if not callable(factory):
        raise TypeError(f"adapter {role} {adapter_id!r} must be a factory")
    return cast(Callable[[AdapterContext], object], factory)
