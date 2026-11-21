"""복제한 저장소에서 모의 또는 설치한 입력으로 보드 실행을 검증한다."""

import argparse
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from math import isfinite
from pathlib import Path

from .adapter_factory import build_adapters
from .adapters.inbound.streaming import run_frames
from .adapters.outbound.frame_probe import FrameProbe
from .settings import read_settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="보드에서 영상과 추론 실행을 확인합니다")
    parser.add_argument("--config", type=Path, help="기본값은 패키지의 board.toml")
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
        settings = read_settings(args.config, bundled="board.toml")
        with ExitStack() as resources:
            adapters = build_adapters(
                settings, resources=resources, record_simulation_calls=False
            )
            run_frames(
                adapters,
                settings,
                FrameProbe(sys.stderr, args.snapshots),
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
