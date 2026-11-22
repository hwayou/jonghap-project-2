"""원본 프레임 메타데이터를 표준 오류로 출력한다."""

import sys

from dilemma_zone.adapter_plugins import AdapterContext

from ..view.frame_probe import FrameProbe


def build(context: AdapterContext) -> FrameProbe:
    return FrameProbe(sys.stderr)
