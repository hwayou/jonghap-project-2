"""메인 스레드에서 HUD 이벤트를 처리하고 수집·추론을 별도로 구동한다."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import sleep

from dilemma_zone.adapters.outbound.view.port import HudDisplayPort
from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.ports.inbound import ReadDrivingStatePort

from ..runtime.driving import DrivingRuntime


def run_visual(
    runtime: DrivingRuntime,
    *,
    state_reader: ReadDrivingStatePort,
    display: HudDisplayPort,
    poll: Callable[[], bool],
    probe: Callable[[DrivingState], None],
    frame_count: int | None,
    fps: float,
    sync: bool,
) -> int:
    stop, ready, painted = Event(), Event(), Event()

    def on_frame(state: DrivingState) -> None:
        probe(state)
        if sync and not stop.is_set():
            ready.set()
            painted.wait()
            painted.clear()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="runtime") as worker:
        session = worker.submit(
            runtime.run,
            on_frame,
            frame_count=frame_count,
            fps=fps,
            sync=sync,
            stop=stop,
        )
        state = None
        try:
            while poll():
                done = session.done()
                frame_ready = ready.is_set()
                if not sync or frame_ready:
                    state = state_reader.snapshot()
                if state is not None:
                    display.render(state)
                if frame_ready:
                    ready.clear()
                    painted.set()
                if done:
                    break
                sleep(1 / 60)
        finally:
            stop.set()
            painted.set()
        return session.result()
