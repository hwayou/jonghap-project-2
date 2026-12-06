"""Run from the repository root with PYTHONPATH=src; emit the synthetic example as CSV."""
import csv
import sys

from dilemma_zone.adapters.outbound.speed._kalman import SpeedState

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(("case", "t_s", "operation", "observation", "speed_mps", "acceleration_mps2", "speed_variance_m2_s2"))


def record(case, t, operation, observation, state):
    writer.writerow((case, t, operation, observation, state.velocity, state.acceleration, state.vv))


initial = SpeedState(velocity=10)
record("delayed_video", 0, "initial_visual_mps", 10, initial)
prior = initial.advance(2, jerk_density=1)
record("delayed_video", 2, "prior", "", prior)
corrected = prior.observe_speed(14, variance=1)
record("delayed_video", 2, "visual_mps", 14, corrected)
for t in (3, 4):
    record("delayed_video", t, "project_from_t2", "", corrected.advance(t - 2, jerk_density=1))

state = SpeedState(velocity=5)
record("constant_acceleration", 0, "initial_visual_mps", 5, state)
for tick in range(1, 17):
    state = state.advance(0.1, jerk_density=1).observe_acceleration(2, variance=0.25)
    record("constant_acceleration", tick / 10, "imu_mps2", 2, state)
