"""설정한 입력과 어댑터로 앱을 실행하고 선택한 화면에 HUD를 표시한다."""

import argparse
import json
import os
import socket
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from math import isfinite
from pathlib import Path
from time import perf_counter, process_time

from .adapter_factory import build_adapters, build_video_output
from .adapters.outbound.camera.video_file import VideoFileCamera
from .adapters.outbound.evidence.drive_log import DriveLog
from .adapters.outbound.view.frame_probe import FrameProbe
from .application.driving_state import DrivingState
from .application.run_stats import RunStats
from .bootstrap import Application, build_application
from .settings import ViewMode, read_settings


@contextmanager
def _report_stats(
    stats: RunStats, app: Application, probe: FrameProbe, source_frames: int | None,
    window_stats: Callable[[], dict[str, int]] | None = None,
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
                    "speed_windows": window_stats() if window_stats else None,
                }
            ),
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="보드에서 영상과 추론 실행을 확인합니다",
        epilog="./run은 config.toml로 실행합니다. ./run status, stop, passenger, mark, report를 지원합니다.",
    )
    parser.add_argument(
        "--config", type=Path, help="앱 실행 설정 (기본값: config.toml)"
    )
    parser.add_argument(
        "--frames",
        type=int,
        help="캡처할 최대 프레임 수 (생략하면 입력 종료 또는 사용자 중단까지 실행)",
    )
    parser.add_argument("--fps", type=float, help="카메라 포트 조회 주기")
    parser.add_argument("--sync", action=argparse.BooleanOptionalAction, help="추론 후 각 프레임을 출력")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--road-test", action="store_true", default=None, help="실차 시험으로 기록")
    mode.add_argument("--live-check", action="store_false", dest="road_test", default=None, help="정차 점검으로 기록")
    parser.add_argument("--full-imu", action="store_true", help="이번 실행의 전체 IMU 표본 저장")
    parser.add_argument(
        "--stats",
        action=argparse.BooleanOptionalAction,
        help="종료 시 프레임·추론 통계와 프로세스 평균 CPU 사용률 출력",
    )
    parser.add_argument("--snapshots", type=Path, help="원본 PPM을 저장할 새 디렉터리")
    args = parser.parse_args(argv)
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be a positive integer")
    try:
        settings = read_settings(args.config)
        if args.fps is None:
            args.fps = settings.run.fps or 30.0
        if not isfinite(args.fps) or args.fps <= 0:
            parser.error("--fps must be a positive finite number")
        if args.sync is None:
            args.sync = settings.run.sync
        if args.stats is None:
            args.stats = settings.run.stats or False
        quota = settings.cpu_quota_percent
        if quota is not None and os.environ.pop("_DILEMMA_CPU_SCOPE", None) != "1":
            command = [
                "systemd-run", "--quiet", "--scope",
                "-p", "AllowedCPUs=0", "-p", f"CPUQuota={quota}%",
                "-p", "CPUQuotaPeriodSec=20ms", "--",
                sys.executable, "-B", "-u", "-m", "dilemma_zone.headless",
                *(sys.argv[1:] if argv is None else argv),
            ]
            os.execvpe(command[0], command, {**os.environ, "_DILEMMA_CPU_SCOPE": "1"})
        with ExitStack() as resources:
            adapters = build_adapters(settings, resources=resources, sync=args.sync,
                                      road_test=args.road_test, full_imu=args.full_imu, config_path=args.config)
            stats = RunStats(adapters.models) if args.stats else None
            app = build_application(adapters, settings, stats=stats)
            probe = build_video_output(
                settings,
                adapters.clock,
                resources,
                log=sys.stderr,
                snapshots=args.snapshots,
                quiet_frames=(settings.logging.road_test or args.road_test
                              or os.environ.get("DILEMMA_FIELD_SERVICE") == "1"),
            )
            notify = os.environ.get("NOTIFY_SOCKET") if os.environ.get("DILEMMA_FIELD_SERVICE") == "1" else None

            def render_frame(state: DrivingState) -> None:
                nonlocal notify
                probe.render(state)
                if not notify or state.latest_frame is None:
                    return
                if {r.model_id for r in state.perception.results} != set(adapters.models):
                    return
                if state.latest_frame.meta.origin == "live" and (
                    state.speed is None or state.speed.value is None or state.speed.issues
                ):
                    return
                # systemd waits for actual camera and inference even with disk recording disabled.
                address = "\0" + notify[1:] if notify.startswith("@") else notify
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                    recorder = adapters.evidence
                    status = f"recording: {recorder.path}" if isinstance(recorder, DriveLog) else "drive log off"
                    sock.sendto(("READY=1\nSTATUS=" + status).encode(), address)
                notify = None
            if stats is not None:
                source_frames = (
                    adapters.camera.reported_frame_count
                    if isinstance(adapters.camera, VideoFileCamera)
                    else None
                )
                resources.enter_context(_report_stats(
                    stats, app, probe, source_frames, getattr(adapters.speed, "window_stats", None)
                ))
            if settings.view.mode == ViewMode.NONE:
                app.runtime.run(
                    render_frame,
                    frame_count=args.frames,
                    fps=args.fps,
                    sync=args.sync,
                )
            else:
                from .adapters.inbound.gui.session import run_visual
                from .adapters.outbound.view.hud_display import open_display
                from .adapters.outbound.view.kms_display import open_kms_display

                kms = settings.view.backend == "kms" or (
                    settings.view.backend == "auto"
                    and os.environ.get("DILEMMA_BOARD_RUN") == "1"
                    and not any(
                        os.environ.get(name)
                        for name in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER")
                    )
                )
                with (
                    open_kms_display(settings, adapters.clock, adapters.models)
                    if kms
                    else open_display(settings, adapters.clock, adapters.models)
                ) as display:
                    run_visual(
                        app.runtime,
                        state_reader=app.store,
                        display=display,
                        poll=display.poll,
                        probe=render_frame,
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
