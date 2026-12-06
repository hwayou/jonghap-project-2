"""설정한 입력과 어댑터로 앱을 실행하고 선택한 화면에 HUD를 표시한다."""

import argparse
import json
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from math import isfinite
from pathlib import Path
from time import perf_counter, process_time

from .adapter_factory import build_adapters, build_video_output
from .adapters.outbound.camera.video_file import VideoFileCamera
from .adapters.outbound.view.frame_probe import FrameProbe
from .application.run_stats import RunStats
from .bootstrap import Application, build_application
from .settings import ViewMode, read_settings


@contextmanager
def _report_stats(
    stats: RunStats, app: Application, probe: FrameProbe, source_frames: int | None
) -> Iterator[None]:
    start, cpu_start = perf_counter(), process_time()
    status = "incomplete"
    try:
        yield
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        elapsed = perf_counter() - start
        cpu = process_time() - cpu_start
        captured = app.store.snapshot().frame_sequence
        print(
            json.dumps(
                {
                    "event": "run_stats",
                    "status": status,
                    "elapsed_s": round(elapsed, 3),
                    "process_cpu_percent": round(100 * cpu / elapsed, 1)
                    if elapsed
                    else None,
                    "source_file_frames": source_frames,
                    "captured_frames": captured,
                    "probe_skipped_frames": captured - probe.frames_reported,
                    "models": {
                        role: count.summary(captured)
                        for role, count in stats.models.items()
                    },
                    "speed_windows": {
                        "ready": stats.speed_windows_ready,
                        **stats.speed.summary(stats.speed_windows_ready),
                    }
                    if app.runtime.speed_estimation is not None
                    else None,
                }
            ),
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="보드에서 영상과 추론 실행을 확인합니다"
    )
    parser.add_argument(
        "--config", type=Path, help="앱 실행 설정 (기본값: config.toml)"
    )
    parser.add_argument(
        "--frames",
        type=int,
        help="캡처할 최대 프레임 수 (생략하면 입력 종료 또는 사용자 중단까지 실행)",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="카메라 포트 조회 주기")
    parser.add_argument("--sync", action="store_true", help="추론 후 각 프레임을 출력")
    parser.add_argument(
        "--stats",
        action="store_true",
        help="종료 시 프레임·추론 통계와 프로세스 평균 CPU 사용률 출력",
    )
    parser.add_argument("--snapshots", type=Path, help="원본 PPM을 저장할 새 디렉터리")
    args = parser.parse_args(argv)
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be a positive integer")
    if not isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be a positive finite number")

    try:
        settings = read_settings(args.config)
        with ExitStack() as resources:
            adapters = build_adapters(settings, resources=resources, sync=args.sync)
            stats = RunStats(adapters.models) if args.stats else None
            app = build_application(adapters, settings, stats=stats)
            probe = build_video_output(
                settings,
                adapters.clock,
                resources,
                log=sys.stderr,
                snapshots=args.snapshots,
            )
            if stats is not None:
                source_frames = (
                    adapters.camera.reported_frame_count
                    if isinstance(adapters.camera, VideoFileCamera)
                    else None
                )
                resources.enter_context(_report_stats(stats, app, probe, source_frames))
            if settings.view.mode == ViewMode.NONE:
                app.runtime.run(
                    probe.render,
                    frame_count=args.frames,
                    fps=args.fps,
                    sync=args.sync,
                )
            else:
                from .adapters.inbound.gui.session import run_visual
                from .adapters.outbound.view.hud_display import open_display
                from .adapters.outbound.view.kms_display import open_kms_display

                with (
                    open_kms_display(settings, adapters.clock, adapters.models)
                    if settings.view.backend == "kms"
                    else open_display(settings, adapters.clock, adapters.models)
                ) as display:
                    run_visual(
                        app.runtime,
                        render=display.render,
                        poll=display.poll,
                        probe=probe.render,
                        frame_count=args.frames,
                        fps=args.fps,
                        sync=args.sync,
                    )
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(2, f"run: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
