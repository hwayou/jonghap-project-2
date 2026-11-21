"""카메라와 모델 패키지가 등록하는 팩터리의 실행 계약."""

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import cast

from .application.ports.clock.port import ClockPort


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
    """선택한 설치 패키지의 팩터리를 반환한다."""
    name = f"{role}.{adapter_id}"
    matches = entry_points(group="dilemma_zone.adapters", name=name)
    if not matches:
        raise ValueError(f"unsupported {role} adapter {adapter_id!r}: install {name!r}")
    if len(matches) != 1:
        raise ValueError(f"duplicate adapter entry point {name!r}")
    factory = next(iter(matches)).load()
    if not callable(factory):
        raise TypeError(f"adapter entry point {name!r} must be a factory")
    return cast(Callable[[AdapterContext], object], factory)
