"""공유 상태의 HUD를 SDL 창 또는 지정 디스플레이에 표시한다."""

import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from importlib import import_module
from typing import Any

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.observation_validation import ObservationValidator
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.model_inference.port import (
    InputRegionProvider,
    ModelInferencePort,
)
from dilemma_zone.settings import Settings, ViewMode

from ..clock._replay import ReplayFrameClock
from .hud import (
    HUD_W,
    HUD_X,
    INPUT_REGIONS,
    LAST_BOTTOM,
    LAST_TOP,
    SIZE,
    RegionModels,
    StatusPanel,
    draw_hud,
)
from .port import HudDisplayPort


def region_models_for(models: Mapping[str, ModelInferencePort]) -> RegionModels:
    return tuple(
        (role, model)
        for role, model in models.items()
        if role in INPUT_REGIONS and isinstance(model, InputRegionProvider)
    )


class HudRenderer(HudDisplayPort):
    def __init__(
        self,
        present: Callable[[Any], None],
        clock: ClockPort,
        settings: Settings,
        region_models: RegionModels = (),
    ) -> None:
        self._present = present
        self.clock = clock
        self.region_models = region_models
        self.validator = ObservationValidator(settings.validation)
        self.interactive = settings.view.mode == ViewMode.WINDOW
        self.expanded = False
        self.scroll = 0
        self._drawn: tuple[int, int, StatusPanel] | None = None

    def render(self, state: DrivingState) -> None:
        if state.latest_frame is None:
            return
        status = StatusPanel.read(
            state,
            state.latest_frame.meta.source_at
            if isinstance(self.clock, ReplayFrameClock)
            else self.clock.now(),
            self.validator,
            interactive=self.interactive,
            expanded=self.expanded,
            scroll=self.scroll,
        )
        key = (
            state.frame_sequence,
            state.perception.input_sequence,
            status,
        )
        if key == self._drawn:
            return
        image = draw_hud(state, status, self.region_models)
        self._present(image)
        self._drawn = key


class HudDisplay(HudRenderer):
    def __init__(
        self,
        pg: Any,
        screen: Any,
        clock: ClockPort,
        settings: Settings,
        region_models: RegionModels = (),
    ) -> None:
        self.pg = pg
        self.screen = screen
        super().__init__(self._flip, clock, settings, region_models)

    def poll(self) -> bool:
        for event in self.pg.event.get():
            if event.type == self.pg.QUIT or (
                event.type == self.pg.KEYDOWN and event.key == self.pg.K_ESCAPE
            ):
                return False
            if event.type in (self.pg.WINDOWEXPOSED, self.pg.WINDOWRESIZED):
                self._drawn = None
            if self.interactive:
                if event.type == self.pg.KEYDOWN and event.key == self.pg.K_d:
                    self._toggle_details()
                elif event.type == self.pg.MOUSEBUTTONDOWN and event.button == 1:
                    bounds = self.pg.Rect((0, 0), SIZE).fit(self.screen.get_rect())
                    if bounds.collidepoint(event.pos):
                        x = (event.pos[0] - bounds.x) * SIZE[0] / bounds.width
                        y = (event.pos[1] - bounds.y) * SIZE[1] / bounds.height
                        if HUD_X <= x < HUD_X + HUD_W and LAST_TOP <= y < LAST_BOTTOM:
                            self._toggle_details()
                elif self.expanded and event.type == self.pg.KEYDOWN:
                    if event.key == self.pg.K_DOWN:
                        if self._drawn is not None:
                            self.scroll = min(
                                self.scroll + 1, self._drawn[2].max_scroll
                            )
                    elif event.key == self.pg.K_UP:
                        self.scroll = max(0, self.scroll - 1)
        return True

    def _toggle_details(self) -> None:
        self.expanded = not self.expanded
        self.scroll = 0

    def _flip(self, image: Any) -> None:
        surface = self.pg.image.frombuffer(image, SIZE, "BGR")
        bounds = surface.get_rect().fit(self.screen.get_rect())
        self.screen.fill((14, 17, 21))
        if bounds.size != SIZE:
            surface = self.pg.transform.smoothscale(surface, bounds.size)
        self.screen.blit(surface, bounds)
        self.pg.display.flip()


@contextmanager
def open_display(
    settings: Settings,
    clock: ClockPort,
    models: Mapping[str, ModelInferencePort] | None = None,
) -> Iterator[HudDisplay]:
    """창 초기화, 이벤트 처리, 표시, 종료는 모두 메인 스레드에서 호출한다."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    pg = import_module("pygame")
    fullscreen = settings.view.mode == ViewMode.DISPLAY
    direct = (
        fullscreen
        and sys.platform.startswith("linux")
        and not any(
            os.environ.get(k) for k in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER")
        )
    )
    if direct:
        os.environ["SDL_VIDEODRIVER"] = "KMSDRM"
    try:
        pg.display.init()
        if not fullscreen and pg.display.get_driver().lower() == "kmsdrm":
            raise RuntimeError(
                "window 모드는 데스크톱 세션에서 실행하세요. 보드 콘솔에서는 display 모드를 사용하세요."
            )
        if pg.display.get_driver() in {"dummy", "offscreen"} and not os.environ.get(
            "SDL_VIDEODRIVER"
        ):
            raise RuntimeError(
                "HUD를 표시할 화면이 없습니다. 디스플레이 연결이나 데스크톱 세션을 확인하세요."
            )
        index = settings.view.display_index
        if index >= pg.display.get_num_displays():
            raise ValueError(
                f"view.display_index={index}에 해당하는 디스플레이가 없습니다"
            )
        size = pg.display.get_desktop_sizes()[index] if fullscreen else SIZE
        screen = pg.display.set_mode(
            size, pg.FULLSCREEN if fullscreen else pg.RESIZABLE, display=index
        )
        pg.display.set_caption("Dilemma Zone   |   Esc: close")
        yield HudDisplay(pg, screen, clock, settings, region_models_for(models or {}))
    except pg.error as exc:
        raise RuntimeError(f"HUD {settings.view.mode.value} 표시 실패: {exc}") from exc
    finally:
        pg.display.quit()
        if direct:
            del os.environ["SDL_VIDEODRIVER"]
