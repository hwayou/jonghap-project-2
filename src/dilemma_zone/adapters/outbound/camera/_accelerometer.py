"""열린 RealSense 장치에서 가속도 스트림만 읽는다."""

from contextlib import ExitStack
from time import time_ns
from typing import Any

from dilemma_zone.adapters.outbound.accelerometer import Vector3
from dilemma_zone.application.ports.clock.port import ClockPort
from dilemma_zone.application.ports.common.dto import (
    Observation,
    ObservationMeta,
    TimePoint,
)


class RealSenseAccelerometer:
    def __init__(
        self,
        rs: Any,
        device: Any,
        clock: ClockPort,
        session_id: str,
        provider: str,
        resources: ExitStack,
    ) -> None:
        self.rs, self.clock = rs, clock
        self.session_id, self.provider = session_id, provider
        self.queue = rs.frame_queue(256)
        for sensor in device.query_sensors():
            profiles = [
                p
                for p in sensor.get_stream_profiles()
                if p.stream_type() == rs.stream.accel
                and p.format() == rs.format.motion_xyz32f
            ]
            if not profiles:
                continue
            with ExitStack() as opened:
                global_time = rs.option.global_time_enabled
                if sensor.supports(global_time) and not sensor.get_option(global_time):
                    sensor.set_option(global_time, 1)
                    opened.callback(sensor.set_option, global_time, 0)
                profile = min(profiles, key=lambda p: p.fps())
                sensor.open(profile)
                opened.callback(sensor.close)
                sensor.start(self.queue)
                opened.callback(sensor.stop)
                resources.enter_context(opened.pop_all())
            return
        raise RuntimeError("no RealSense accelerometer stream")

    def read_accelerations(self) -> tuple[Observation[Vector3], ...]:
        samples = []
        for _ in range(self.queue.size()):
            frame = self.queue.poll_for_frame()
            if not frame:
                break
            domain = frame.get_frame_timestamp_domain()
            if domain not in (
                self.rs.timestamp_domain.global_time,
                self.rs.timestamp_domain.system_time,
            ):
                continue
            source_ns = round(frame.get_timestamp() * 1e6)
            received = self.clock.now()
            aligned_ns = received.ns - max(0, time_ns() - source_ns)
            if aligned_ns < 0:
                continue
            motion = frame.as_motion_frame().get_motion_data()
            samples.append(
                Observation(
                    value=Vector3(x=motion.x, y=motion.y, z=motion.z),
                    meta=ObservationMeta(
                        session_id=self.session_id,
                        record_id=f"accel-{frame.get_frame_number()}",
                        provider_id=self.provider,
                        origin="live",
                        source_at=TimePoint(
                            clock_id=f"{self.provider}:{domain}", ns=source_ns
                        ),
                        aligned_at=TimePoint(clock_id=received.clock_id, ns=aligned_ns),
                        received_at=received,
                    ),
                )
            )
        return tuple(samples)
