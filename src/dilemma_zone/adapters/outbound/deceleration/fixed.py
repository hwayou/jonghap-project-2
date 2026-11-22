"""고정 감속값과 적용 근거를 제공한다."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.common.dto import DrivingContext
from dilemma_zone.application.ports.deceleration.dto import DecelerationPolicy

REFERENCE_DECELERATION = DecelerationPolicy(
    version="fhwa-yellow-reference-v1",
    source=(
        "FHWA Traffic Signal Timing Manual (2008), section 5.3.2, 10 ft/s²; "
        "https://ops.fhwa.dot.gov/publications/fhwahop08024/chapter5.htm"
    ),
    applicability=(
        "Reference assumption for expected yellow-signal response; constant deceleration, "
        "no grade or traction adjustment; vehicle and road capability not verified"
    ),
    deceleration_mps2=3.048,
)


class FixedDecelerationAdapter:
    """모든 주행 맥락에 같은 감속값을 반환한다."""

    def __init__(self, policy: DecelerationPolicy = REFERENCE_DECELERATION) -> None:
        self._policy = policy

    def read_deceleration_value(self, context: DrivingContext) -> DecelerationPolicy:
        return self._policy


def build(context: AdapterContext) -> FixedDecelerationAdapter:
    return FixedDecelerationAdapter()
