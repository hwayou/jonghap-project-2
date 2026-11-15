"""런타임·구동 어댑터가 호출하고 앱 유스케이스가 구현하는 진입점."""

from typing import Protocol

from dilemma_zone.application.contracts import (
    DeliveryReceipt,
    DrivingState,
)


class CollectDrivingStatePort(Protocol):
    """UC-01: 외부 주행정보를 모아 주행상태의 관측 영역을 갱신한다.

    수집 타이머·관측 갱신 감지 어댑터가 호출하고 CollectDrivingStateService가
    구현한다. 관측 조회 아웃바운드 포트로 값을 읽어 부분 갱신한 뒤 최신
    DrivingState를 반환한다. 판정 알고리즘·알림 정책에는 의존하지 않는다.
    수집 완료 후 UC-02를 실행하는 순서는 런타임이 조율한다.
    """

    def collect(self) -> DrivingState: ...


class EvaluateDrivingStatePort(Protocol):
    """UC-02: 수집된 관측을 판정하고 판정·근거·요구 알림 상태를 갱신한다.

    수집 완료 후 또는 판정 주기에 런타임이 호출하며 EvaluateDrivingStateService가
    구현한다. 외부 판정 포트로 정지·통과 조건을 구한 뒤 내부 도메인 알림 정책을
    적용한다. 새 관측이 없어도 시간 경과에 따른 만료·잔여시간을 재평가할 수 있다.
    반환값은 최신 주행상태이며, 호출 도중 새 관측이 들어오면 이전 버전의 판정은
    현재 상태에 반영하지 않는다. 알림의 실제 전달은 UC-03이 담당한다.
    """

    def evaluate(self) -> DrivingState: ...


class DeliverNotificationPort(Protocol):
    """UC-03: 주행상태를 확인해 필요한 알림을 전달하고 전달 결과를 기록한다.

    알림 폴링 타이머·메시지 큐 소비자가 호출하며 DeliverNotificationService가
    구현한다. 관측·판정 버전과 유효성, 마지막 전달·반복 정책을 확인한 뒤
    NotificationPort를 호출한다. 포트 자체가 폴링이나 큐를 생성하지는 않는다.

    실제 전달을 시도하면 성공·실패를 담은 DeliveryReceipt를 반환한다.
    반복 억제 등으로 새 전달이 필요 없으면 None을 반환하며, 이는 실패가 아니다.
    """

    def deliver(self) -> DeliveryReceipt | None: ...


class OutputDrivingStatePort(Protocol):
    """UC-04: 주행상태를 출력 어댑터에 전달하고 출력 결과를 기록한다.

    화면 등의 갱신 주기에 런타임이 호출하며 OutputDrivingStateService가 구현한다.
    일관된 스냅샷과 현재 유효한 판정을 OutputPort로 전달한 뒤, 처리 버전·시각과
    성공·실패를 담은 DeliveryReceipt를 반환한다. 출력 실패는 판정 결과와 구분해
    기록하며, 구체적인 화면 구성은 출력 어댑터가 담당한다.
    """

    def output(self) -> DeliveryReceipt: ...
