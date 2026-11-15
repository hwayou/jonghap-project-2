"""앱이 호출하고 관측·알고리즘·알림·출력 어댑터가 구현하는 계약."""

from typing import Protocol

from dilemma_zone.application.contracts import (
    DilemmaZoneInput,
    DilemmaZoneResult,
    DrivingContext,
    EvidenceRecord,
    MotionObservations,
    NotificationRequest,
    Observation,
    OutputRequest,
    SignalState,
    SignalTiming,
    TimePoint,
)


class ClockPort(Protocol):
    """수집·판정·전달에 사용할 공통 현재 시각을 제공한다.

    UC-01~04가 호출한다. 실제 시계 또는 시험용 제어 시계가 구현하므로
    서비스가 시스템 시각에 직접 의존하지 않고 만료·반복 경계를 시험할 수 있다.
    관측의 공통 시각과 비교할 때는 TimePoint.clock_id가 일치해야 한다.
    """

    def now(self) -> TimePoint: ...


class ReadSpeedObservationPort(Protocol):
    """자차 속도를 취득·추정 방식과 독립적으로 조회한다.

    UC-01이 호출하고 IMU·영상 추정 또는 차량 속도 어댑터가 구현한다.
    속력은 m/s 단위의 0 이상 유한값이며, 원천 시각·출처·품질을 함께 반환한다.
    실제 정차인 0과 취득 불가인 Observation(value=None, issues=...)를 구분한다.
    """

    def read_speed(self) -> Observation[float] | None: ...


class ReadDirectionPort(Protocol):
    """판정 대상을 선택하는 데 필요한 진행 방향과 주행 맥락을 조회한다.

    UC-01이 다른 대상별 관측을 조회하기 전에 호출한다. 경로 정보·설정 등의
    어댑터는 접근·진행 방향·신호·정지선 식별자를 DrivingContext로 제공한다.
    확정하지 못한 방향·대상은 UNKNOWN 또는 None으로 표현한다.
    이 값은 신호·거리·황색시간 조회의 context 인자로 전달된다.
    """

    def read_direction(self) -> Observation[DrivingContext] | None: ...


class ReadSignalPort(Protocol):
    """현재 주행 맥락에 적용할 신호의 상태와 황색 전환 사건을 조회한다.

    UC-01이 호출하고 신호 인식·대상 선택 어댑터가 구현한다. context는
    방향 조회 결과이며, 정보가 없으면 None일 수 있다. 반환값에는 신호·접근
    식별자, 방향, 색상, 황색 전환 식별자와 확인된 시작 시각을 담는다.
    UC-02가 맥락과 반환 신호의 대응을 검증해 다른 차량·방향의 신호를 제외한다.
    """

    def read_signal(
        self, context: DrivingContext | None
    ) -> Observation[SignalState] | None: ...


class ReadMotionPort(Protocol):
    """정지선 거리·예상 도달시간·가속도를 항목별 관측으로 조회한다.

    UC-01이 호출하고 거리·주행 상태 추정 어댑터가 구현한다. context는
    대상 정지선 선택에 사용한다. 거리의 단위는 m, 도달시간은 s,
    가속도는 m/s²이며 음수 가속도도 허용한다.

    항목마다 별도의 관측 시각·제공자·품질을 유지한다. 거리·도달시간에는
    대상 정지선 ID를 기록한다. 반환 컨테이너의 각 항목이 None이면 새 표본이
    없는 것이며, 취득 불가는 해당 항목의 Observation에 사유를 담는다.
    """

    def read_motion(self, context: DrivingContext | None) -> MotionObservations: ...


class ReadSignalTimingPort(Protocol):
    """적용 신호·방향의 황색 지속시간과 그 출처를 조회한다.

    UC-01이 호출하고 설정·신호 시간 정보 어댑터가 구현한다. context로
    조회 대상을 지정하고, 반환값에는 신호 ID·방향·양의 지속시간(s)을 담는다.
    UC-02는 이 값과 황색 시작 시각으로 판정 시각의 잔여시간을 구한다.
    모르는 지속시간을 임의 기본값으로 채우지 않고 취득 불가 사유로 제공한다.
    """

    def read_timing(
        self, context: DrivingContext | None
    ) -> Observation[SignalTiming] | None: ...


class EvaluateDilemmaZonePort(Protocol):
    """정지·통과 조건의 계산을 교체 가능한 외부 알고리즘에 맡긴다.

    UC-02가 검증한 관측·판정 시각·설정을 DilemmaZoneInput으로 전달하고,
    판정 어댑터가 알고리즘을 실행해 DilemmaZoneResult를 반환한다.
    결과의 세션·관측 버전·대상·황색 사건·설정 버전은 요청과 대응해야 한다.
    두 조건은 bool 두 개로, 판단불가는 둘 다 None과 사유로 표현한다.

    경고 여부는 UC-02가 별도의 내부 도메인 알림 정책으로 결정한다.
    실행 실패는 예외로 알리며, UC-02가 이를 판단불가 사유로 기록한다.
    """

    def evaluate(self, request: DilemmaZoneInput) -> DilemmaZoneResult: ...


class NotificationPort(Protocol):
    """결정된 경고·해제·판단불가 상태를 실제 알림 수단에 전달한다.

    UC-03이 호출하고 소리·음성·LED 등의 어댑터가 구현한다. request에는
    요구 알림 상태와 판정 근거가 들어 있으며, 어댑터는 이를 실제 표현으로
    변환한다. 호출 실패는 예외로 알리고 UC-03이 전달 실패로 기록한다.

    같은 전달의 재시도는 동일한 delivery_key를 사용한다. 어댑터는 이 키로
    중복 실행을 제거해야 하며, 정상 반환 후의 반복 여부는 UC-03이 관리한다.
    """

    def notify(self, request: NotificationRequest) -> None: ...


class OutputPort(Protocol):
    """공통 주행상태의 한 스냅샷을 화면 등의 출력 수단으로 전달한다.

    UC-04가 호출하고 화면·모니터링 어댑터가 구현한다. request.snapshot에서
    관측·처리 상태를 읽고, 현재 유효한 판정은 current_assessment로 확인한다.
    current_assessment가 None이면 대기·만료 상태를 구분해 표시한다.
    표시 형식은 어댑터에서 정하며, 출력 실패는 예외로 알린다.
    """

    def output(self, request: OutputRequest) -> None: ...


class EvidencePort(Protocol):
    """수집·판정·알림·출력의 근거를 외부 기록 수단에 남긴다.

    UC-01~04가 호출하고 파일·DB·시험용 메모리 기록 어댑터가 구현한다.
    record의 작업 종류·시각·스냅샷·실패 사유를 함께 기록한다. 판정 작업에서는
    별도의 assessment도 보존해, 새 관측 때문에 폐기된 결과를 추적할 수 있다.
    기록 예외는 앱이 recording_issue에 남기며 판정·전달 결과와 구분한다.
    """

    def record(self, record: EvidenceRecord) -> None: ...
