"""보드의 관성 측정 장치 입력 어댑터 구현용 골격."""

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.imu.dto import ImuSample
from dilemma_zone.application.ports.imu.port import ReadImuSamplesPort


class BoardImu(ReadImuSamplesPort):
    def __init__(self, context: AdapterContext) -> None:
        # TODO: IMU 표본 스트림을 열고 세션 종료 시 해제하도록 context.resources에 등록한다.
        raise NotImplementedError("보드 IMU 초기화")

    def read_samples(self) -> tuple[ImuSample, ...]:
        # TODO: 새 표본마다 3축 가속도(m/s²)와 각속도(rad/s)를 같은 측정 시각으로 묶는다.
        # meta에 원래 측정 시각, 앱 수신 시각, 카메라와 비교할 정렬 시각 및 origin="live"를 담는다.
        # 새 표본이 없으면 ()를 반환하고, 읽기 실패는 예외로 알린다.
        raise NotImplementedError("보드 IMU 표본 읽기")


def build(context: AdapterContext) -> BoardImu:
    return BoardImu(context)
