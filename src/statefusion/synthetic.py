"""Synthetic trajectories that obey the filter's kinematic model exactly.

Used by the test-suite: on these, a correctly implemented filter with matching noise must be
statistically consistent, which isolates implementation bugs from real-data model mismatch.
"""

from __future__ import annotations

import numpy as np

from statefusion.data import GroundTruth


def racetrack(duration_s: float = 60.0, rate_hz: float = 100.0, slip: float = 0.4) -> GroundTruth:
    """A lap-like drive: accelerating straights, braking, and a slalom with lateral slip.

    Velocities and yaw rate are smooth analytic signals; heading and position are integrated
    with a fine trapezoidal rule, and the IMU specific forces are derived from the model, so
    ``a_x = dv_x/dt - omega v_y`` and ``a_y = dv_y/dt + omega v_x`` hold to round-off.
    """
    t = np.arange(0.0, duration_s, 1.0 / rate_hz)
    vx = 20.0 + 8.0 * np.sin(2 * np.pi * t / 20.0)
    wz = 0.25 * np.sin(2 * np.pi * t / 9.0) + 0.1 * np.sin(2 * np.pi * t / 31.0)
    vy = slip * np.sin(2 * np.pi * t / 9.0 + 0.4)
    dvx = np.gradient(vx, t)
    dvy = np.gradient(vy, t)
    dt = np.diff(t)
    yaw = np.concatenate([[0.3], 0.3 + np.cumsum(0.5 * (wz[1:] + wz[:-1]) * dt)])
    ve = vx * np.cos(yaw) - vy * np.sin(yaw)
    vn = vx * np.sin(yaw) + vy * np.cos(yaw)
    px = np.concatenate([[0.0], np.cumsum(0.5 * (ve[1:] + ve[:-1]) * dt)])
    py = np.concatenate([[0.0], np.cumsum(0.5 * (vn[1:] + vn[:-1]) * dt)])
    return GroundTruth(
        t=t,
        px=px,
        py=py,
        yaw=(yaw + np.pi) % (2 * np.pi) - np.pi,
        vx=vx,
        vy=vy,
        wz=wz,
        ax=dvx - wz * vy,
        ay=dvy + wz * vx,
    )
