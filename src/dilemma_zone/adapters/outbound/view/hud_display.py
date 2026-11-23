"""공유 상태의 HUD를 SDL 창 또는 지정 디스플레이에 표시한다."""

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from typing import Any

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.observation_validation import ObservationValidator
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.settings import Settings, ViewMode

from ..clock._replay import ReplayFrameClock
from .hud import HUD_W, HUD_X, LAST_BOTTOM, LAST_TOP, SIZE, StatusPanel, draw_hud


class HudDisplay:
    def __init__(
        self, pg: Any, screen: Any, clock: ClockPort, settings: Settings
    ) -> None:
        self.pg = pg
        self.screen = screen
        self.clock = clock
        self.validator = ObservationValidator(settings.validation)
        self.interactive = settings.view.mode == ViewMode.WINDOW
        self.expanded = False
        self.scroll = 0
        self._drawn: tuple[int, int, StatusPanel, tuple[int, int]] | None = None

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
            self.screen.get_size(),
        )
        if key == self._drawn:
            return
        image = draw_hud(state, status)
        surface = self.pg.image.frombuffer(image, SIZE, "BGR")
        bounds = surface.get_rect().fit(self.screen.get_rect())
        self.screen.fill((14, 17, 21))
        if bounds.size != SIZE:
            surface = self.pg.transform.smoothscale(surface, bounds.size)
        self.screen.blit(surface, bounds)
        self.pg.display.flip()
        self._drawn = key


@contextmanager
def open_display(settings: Settings, clock: ClockPort) -> Iterator[HudDisplay]:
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
        yield HudDisplay(pg, screen, clock, settings)
    except pg.error as exc:
        raise RuntimeError(f"HUD {settings.view.mode.value} 표시 실패: {exc}") from exc
    finally:
        pg.display.quit()
        if direct:
            del os.environ["SDL_VIDEODRIVER"]
