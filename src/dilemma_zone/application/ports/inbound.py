"""런타임이 수집·추론·판정·알림·출력을 요청하는 포트."""

from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import AbstractContextManager
from typing import Protocol

from dilemma_zone.application.driving_state import DrivingState
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.common.dto import DeliveryReceipt


class CollectHardwarePort(Protocol):
    """추론 입력을 버퍼에 저장하고 하드웨어 관측을 갱신한다(UC-01A).

    모델 실행과 독립적으로 호출할 수 있다. 수집 후의 주행상태를 반환한다.
    """

    def capture(self, limit: int | None = None) -> Iterator[DrivingState]:
        """카메라 입력을 한 번 읽고, 순회하면서 프레임 참조를 담은 스냅샷을 게시한다."""
        ...

    def collect(self, frames: tuple[CameraFrame, ...] | None = None) -> DrivingState:
        """frames가 주어지면 공유 상태에서 선택한 프레임을 사용한다."""
        ...


class InferModelsPort(Protocol):
    """같은 입력으로 각 모델을 실행하고 추론 결과를 반영한다(UC-01B).

    버퍼에서 입력을 확보할 수 없으면 현재 주행상태를 그대로 반환한다.
    """

    def infer(self) -> DrivingState: ...

    def open_workers(
        self, after_inference: Callable[[], None] | None = None
    ) -> AbstractContextManager[Callable[[], Future[DrivingState]]]:
        """모델마다 전용 워커를 열고, 공유 입력 하나를 제출하는 함수를 제공한다."""
        ...


class EstimateVideoSpeedPort(Protocol):
    """캡처와 독립적으로 준비된 영상 구간의 속도를 갱신한다."""

    def offer(self, frame: CameraFrame) -> None: ...

    def estimate_latest(self) -> bool:
        """새 구간의 추정 결과를 상태에 반영했으면 True를 반환한다."""
        ...


class DecideDilemmaZonePort(Protocol):
    """현재 관측으로 판정과 알림 상태를 정하고 최신 주행상태를 반환한다(UC-02).

    새 관측이 없어도 호출 시각을 기준으로 관측 만료 여부와 황색 신호의
    남은 시간을 다시 확인한다. 판정 도중 관측 버전이 바뀌면 그 판정은 저장하지 않는다.
    """

    def decide(self) -> DrivingState: ...


class DeliverNotificationPort(Protocol):
    """현재 판정과 반복 정책에 따라 알림을 전달한다(UC-03).

    전달을 시도하면 성공 여부와 실패 사유를 기록해 반환한다.
    반복 정책에 따라 전달을 건너뛰면 None을 반환한다.
    """

    def deliver(self) -> DeliveryReceipt | None: ...


class OutputDrivingStatePort(Protocol):
    """같은 스냅샷에서 읽은 주행상태와 유효한 판정을 출력한다(UC-04).

    출력을 시도한 상태 버전과 처리 시각, 성공 여부를 반환한다.
    출력 실패는 판정과 별도로 기록한다.
    """

    def output(self) -> DeliveryReceipt: ...
