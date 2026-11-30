"""Consumer-grade sensor error model applied on top of the OXTS reference.

The OXTS unit is far better than what a production ECU or a GPS/IMU logger sees. To make the
estimation problem realistic (and to *know* the true sensor errors, which is what makes full
state NEES possible) we corrupt its channels with a documented, seeded error model:

* **IMU (100 Hz)**: yaw-rate gyro and two horizontal accelerometers, each with white noise plus
  a bias that starts at a random constant and then performs a random walk.
* **Wheel speed (50 Hz)**: longitudinal speed multiplied by an unknown scale factor (tyre
  rolling radius error, typically 1-3 %) plus white noise.
* **GNSS (5 Hz)**: ENU position and Doppler velocity with white noise, and optional outages
  (tunnels, pit lane, bridges) where no fix is delivered.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from statefusion.data import GroundTruth


@dataclass(frozen=True)
class SensorSpec:
    imu_rate_hz: float = 100.0
    gyro_noise: float = 0.004  # rad/s per sample (1 sigma)
    gyro_bias0: float = 0.005  # rad/s, initial bias spread (~0.3 deg/s, MEMS grade)
    gyro_bias_rw: float = 2e-5  # rad/s/sqrt(s)
    accel_noise: float = 0.05  # m/s^2 per sample
    accel_bias0: float = 0.10  # m/s^2
    accel_bias_rw: float = 2e-4  # m/s^2/sqrt(s)
    wheel_rate_hz: float = 50.0
    wheel_noise: float = 0.05  # m/s
    wheel_scale0: float = 0.02  # spread of the scale factor around 1
    gps_rate_hz: float = 5.0
    gps_pos_noise: float = 1.5  # m, per axis
    gps_vel_noise: float = 0.10  # m/s, per axis
    gps_outages: tuple[tuple[float, float], ...] = field(default_factory=tuple)  # (start, end) s


@dataclass
class Measurements:
    """All sensor streams aligned to the ground-truth sample grid.

    ``gps_idx``/``wheel_idx`` hold the ground-truth sample index at which each measurement is
    delivered; ``bias`` holds the true (simulated) sensor error state at every sample so that the
    filters' bias/scale estimates can be scored too.
    """

    t: np.ndarray
    imu: np.ndarray  # (N, 3): measured yaw rate, forward accel, lateral accel
    gps_idx: np.ndarray
    gps: np.ndarray  # (M, 4): east, north, v_east, v_north
    wheel_idx: np.ndarray
    wheel: np.ndarray  # (K,)
    bias: np.ndarray  # (N, 4): true gyro bias, ax bias, ay bias, wheel scale


def _random_walk(rng: np.random.Generator, n: int, dt: np.ndarray, x0: float, q: float):
    steps = rng.normal(0.0, 1.0, n - 1) * q * np.sqrt(dt)
    return x0 + np.concatenate([[0.0], np.cumsum(steps)])


def _schedule(t: np.ndarray, rate_hz: float) -> np.ndarray:
    """Indices of the first sample at or after each tick of a clock running at ``rate_hz``."""
    ticks = np.arange(t[0], t[-1], 1.0 / rate_hz)
    idx = np.unique(np.searchsorted(t, ticks))
    return idx[idx < len(t)]


def simulate(gt: GroundTruth, spec: SensorSpec, seed: int | None = None) -> Measurements:
    rng = np.random.default_rng(seed)
    n = len(gt)
    dt = np.diff(gt.t)

    bg = _random_walk(rng, n, dt, rng.normal(0, spec.gyro_bias0), spec.gyro_bias_rw)
    bax = _random_walk(rng, n, dt, rng.normal(0, spec.accel_bias0), spec.accel_bias_rw)
    bay = _random_walk(rng, n, dt, rng.normal(0, spec.accel_bias0), spec.accel_bias_rw)
    scale = np.full(n, 1.0 + rng.normal(0, spec.wheel_scale0))

    imu = np.column_stack(
        [
            gt.wz + bg + rng.normal(0, spec.gyro_noise, n),
            gt.ax + bax + rng.normal(0, spec.accel_noise, n),
            gt.ay + bay + rng.normal(0, spec.accel_noise, n),
        ]
    )

    wheel_idx = _schedule(gt.t, spec.wheel_rate_hz)
    wheel = scale[wheel_idx] * gt.vx[wheel_idx] + rng.normal(0, spec.wheel_noise, len(wheel_idx))

    gps_idx = _schedule(gt.t, spec.gps_rate_hz)
    for start, stop in spec.gps_outages:
        tt = gt.t[gps_idx]
        gps_idx = gps_idx[(tt < start) | (tt >= stop)]
    c, s = np.cos(gt.yaw[gps_idx]), np.sin(gt.yaw[gps_idx])
    vx, vy = gt.vx[gps_idx], gt.vy[gps_idx]
    m = len(gps_idx)
    gps = np.column_stack(
        [
            gt.px[gps_idx] + rng.normal(0, spec.gps_pos_noise, m),
            gt.py[gps_idx] + rng.normal(0, spec.gps_pos_noise, m),
            vx * c - vy * s + rng.normal(0, spec.gps_vel_noise, m),
            vx * s + vy * c + rng.normal(0, spec.gps_vel_noise, m),
        ]
    )
    return Measurements(
        t=gt.t,
        imu=imu,
        gps_idx=gps_idx,
        gps=gps,
        wheel_idx=wheel_idx,
        wheel=wheel,
        bias=np.column_stack([bg, bax, bay, scale]),
    )
