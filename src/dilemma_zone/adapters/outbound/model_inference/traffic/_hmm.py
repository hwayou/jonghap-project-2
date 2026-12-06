"""같은 신호등의 색을 추정하는 3상태 온라인 은닉 마르코프 필터."""

from math import exp

from dilemma_zone.application.ports.common.dto import SignalColor
from dilemma_zone.settings import SignalTargetSettings

COLORS = (SignalColor.RED, SignalColor.YELLOW, SignalColor.GREEN)


class SignalColorHMM:
    def __init__(self, settings: SignalTargetSettings) -> None:
        self.settings = settings
        self.posterior = dict.fromkeys(COLORS, 1 / len(COLORS))
        self.color = SignalColor.UNKNOWN

    def update(self, observed: SignalColor, score: float, dt_s: float) -> None:
        uniform = 1 / len(COLORS)
        retain = exp(-dt_s / self.settings.hmm_memory_s)
        # 모델 점수 0은 무정보, 1은 설정한 관측 정확도에 해당한다.
        match = uniform + score * (self.settings.hmm_observation_accuracy - uniform)
        mismatch = (1 - match) / (len(COLORS) - 1)
        weights = {}
        for color, probability in self.posterior.items():
            prior = retain * probability + (1 - retain) * uniform
            weights[color] = prior * (match if color == observed else mismatch)
        total = sum(weights.values())
        self.posterior = {color: weight / total for color, weight in weights.items()}
        best = max(COLORS, key=self.posterior.__getitem__)
        if self.posterior[best] >= self.settings.hmm_switch_probability:
            self.color = best
