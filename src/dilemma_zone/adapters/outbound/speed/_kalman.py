"""종방향 속도·가속도의 2상태 칼만 필터. 시간은 초, 값은 SI 단위다."""

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class SpeedState:
    velocity: float
    acceleration: float = 0.0
    # 대칭 공분산 행렬의 (v,v), (v,a), (a,a) 성분.
    vv: float = 1.0
    va: float = 0.0
    aa: float = 1.0

    def advance(self, dt: float, jerk_density: float) -> "SpeedState":
        # 일정 가속도 전이와 연속 백색 jerk의 이산 과정 잡음.
        v = self.velocity + self.acceleration * dt
        return SpeedState(
            max(0.0, v),
            0.0 if v < 0 else self.acceleration,
            self.vv + 2 * dt * self.va + dt**2 * self.aa + jerk_density * dt**3 / 3,
            self.va + dt * self.aa + jerk_density * dt**2 / 2,
            self.aa + jerk_density * dt,
        )

    def observe_speed(self, value: float, variance: float) -> "SpeedState":
        innovation = value - self.velocity
        s = self.vv + variance
        return SpeedState(
            max(0.0, self.velocity + self.vv / s * innovation),
            self.acceleration + self.va / s * innovation,
            self.vv * variance / s,
            self.va * variance / s,
            self.aa - self.va**2 / s,
        )

    def observe_acceleration(self, value: float, variance: float) -> "SpeedState":
        innovation = value - self.acceleration
        s = self.aa + variance
        return replace(
            self,
            velocity=max(0.0, self.velocity + self.va / s * innovation),
            acceleration=self.acceleration + self.aa / s * innovation,
            vv=self.vv - self.va**2 / s,
            va=self.va * variance / s,
            aa=self.aa * variance / s,
        )
