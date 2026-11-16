"""Run the four injected decision combinations using the common application builder."""

from .adapter_factory import build_adapters
from .adapters.simulation import InjectedConditionCalculator
from .bootstrap import Application, build_application, run_application
from .settings import load_settings


def run_demo(app: Application, algorithm: InjectedConditionCalculator) -> None:
    for can_stop, can_pass in (
        (True, False),
        (False, True),
        (True, True),
        (False, False),
    ):
        algorithm.can_stop, algorithm.can_pass = can_stop, can_pass
        run_application(app)


def main() -> None:
    settings = load_settings()
    adapters = build_adapters(settings)
    if not isinstance(adapters.algorithm, InjectedConditionCalculator):
        raise ValueError("the four-case demo requires the injected algorithm adapter")
    app = build_application(adapters, settings)
    run_demo(app, adapters.algorithm)


if __name__ == "__main__":
    main()
