"""설정한 입력과 어댑터로 화면 없이 앱을 검증한다."""

import argparse
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from math import isfinite
from pathlib import Path

from .adapter_factory import build_adapters, build_video_output
from .adapters.inbound.streaming import run_frames
from .settings import read_settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="보드에서 영상과 추론 실행을 확인합니다")
    parser.add_argument("--config", type=Path, help="앱 실행 설정 (기본값: config.toml)")
    parser.add_argument("--frames", type=int, default=60, help="캡처할 프레임 수")
    parser.add_argument("--fps", type=float, default=30.0, help="카메라 포트 조회 주기")
    parser.add_argument("--sync", action="store_true", help="추론 후 각 프레임을 출력")
    parser.add_argument("--snapshots", type=Path, help="원본 PPM을 저장할 새 디렉터리")
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error("--frames must be a positive integer")
    if not isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be a positive finite number")

    try:
        settings = read_settings(args.config)
        with ExitStack() as resources:
            adapters = build_adapters(settings, resources=resources)
            video_output = build_video_output(
                settings, adapters.clock, resources, log=sys.stderr, snapshots=args.snapshots
            )
            run_frames(
                adapters,
                settings,
                video_output,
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
