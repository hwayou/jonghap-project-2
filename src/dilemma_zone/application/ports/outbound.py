"""앱이 호출하고 관측·알고리즘·알림·출력 어댑터가 구현하는 계약."""

from typing import Protocol

from dilemma_zone.application.contracts import (
    CameraFrame,
    DecelerationPolicy,
    DilemmaZoneInput,
    DilemmaZoneResult,
    DrivingContext,
    EvidenceRecord,
    ImuSample,
    ModelInput,
    ModelResult,
    NotificationRequest,
    Observation,
    OutputRequest,
    TimePoint,
)


class ClockPort(Protocol):
    """수집·판정·전달에 사용할 공통 현재 시각을 제공한다.

    UC-01A·01B·02·03·04가 호출한다. 실제 시계 또는 시험용 제어 시계가 구현하므로
    서비스가 시스템 시각에 직접 의존하지 않고 만료·반복 경계를 시험할 수 있다.
    관측의 공통 시각과 비교할 때는 TimePoint.clock_id가 일치해야 한다.
    """

    def now(self) -> TimePoint: ...


class ReadSpeedObservationPort(Protocol):
    """자차 속도를 취득·추정 방식과 독립적으로 조회한다.

    UC-01A가 호출하고 GPS 등 속도 제공 어댑터가 구현한다.
    속력은 m/s 단위의 0 이상 유한값이며, 원천 시각·출처·품질을 함께 반환한다.
    실제 정차인 0과 취득 불가인 Observation(value=None, issues=...)를 구분한다.
    """

    def read_speed(self) -> Observation[float] | None: ...


class ReadCameraFramesPort(Protocol):
    """촬영 시각이 대응하는 RGB·depth 묶음을 읽는다. 빈 튜플은 새 입력 없음이다.

    카메라 어댑터가 depth를 원본 RGB 좌표에 정렬하고 CameraFrame으로 반환한다.
    깊이는 패딩 없는 uint16 little-endian 형식이며 scale_m으로 미터로 환산한다.
    공통 촬영 메타데이터의 calibration_id로 적용한 보정정보를 식별한다.
    RGB 또는 depth 취득 실패는 예외로 알리며, 이전 depth를 새 RGB에 붙이지 않는다.
    """

    def read_frames(self) -> tuple[CameraFrame, ...]: ...


class ReadImuSamplesPort(Protocol):
    """UC-01A reads IMU samples; an empty tuple means no new samples."""

    def read_samples(self) -> tuple[ImuSample, ...]: ...


class ModelInferencePort(Protocol):
    """UC-01B passes shared immutable inputs to each configured model.

    Results must identify the model, version, input sequence, frame and input time.
    On return or exception the adapter must no longer use the input. The adapter
    never accesses the application's buffer or DrivingState directly.
    """

    def infer(self, model_input: ModelInput) -> ModelResult: ...


class ReadDecelerationPolicyPort(Protocol):
    """UC-02가 검증한 주행 맥락에 적용할 제동 감속도 정책을 조회한다.

    센서의 현재 가속도가 아닌 계산에 사용할 양수 감속도(m/s²)를 반환한다.
    제공자는 출처·적용 조건·버전을 포함한 불변 정책을 반환하고, 조회 실패나
    적용할 수 없는 맥락은 예외로 알린다. UC-02는 실패 시 계산을 호출하지 않는다.
    """

    def read_policy(self, context: DrivingContext) -> DecelerationPolicy: ...


class CalculateDilemmaZoneConditionsPort(Protocol):
    """정지·통과 조건의 계산을 교체 가능한 외부 알고리즘에 맡긴다.

    UC-02가 검증한 관측·판정 시각·설정을 DilemmaZoneInput으로 전달하고,
    판정 어댑터가 알고리즘을 실행해 DilemmaZoneResult를 반환한다.
    결과의 세션·관측 버전·대상·황색 사건·설정 및 감속도 정책 버전은 요청과 대응해야 한다.
    두 조건은 bool 두 개로, 판단불가는 둘 다 None과 사유로 표현한다.

    경고 여부는 UC-02가 별도의 내부 도메인 알림 정책으로 결정한다.
    실행 실패는 예외로 알리며, UC-02가 이를 판단불가 사유로 기록한다.
    """

    def calculate(self, request: DilemmaZoneInput) -> DilemmaZoneResult: ...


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
    관측·처리 상태를 읽고, 현재 유효한 판정은 current_decision로 확인한다.
    current_decision가 None이면 대기·만료 상태를 구분해 표시한다.
    표시 형식은 어댑터에서 정하며, 출력 실패는 예외로 알린다.
    """

    def output(self, request: OutputRequest) -> None: ...


class EvidencePort(Protocol):
    """수집·판정·알림·출력의 근거를 외부 기록 수단에 남긴다.

    UC-01~04가 호출하고 파일·DB·시험용 메모리 기록 어댑터가 구현한다.
    record의 작업 종류·시각·스냅샷·실패 사유를 함께 기록한다. 판정 작업에서는
    별도의 decision도 보존해, 새 관측 때문에 폐기된 결과를 추적할 수 있다.
    기록 예외는 앱이 recording_issue에 남기며 판정·전달 결과와 구분한다.
    """

    def record(self, record: EvidenceRecord) -> None: ...
