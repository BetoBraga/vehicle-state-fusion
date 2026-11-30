"""Planar vehicle kinematics driven by IMU, with GNSS and wheel-speed observation models.

State (n = 9)::

    x = [p_E, p_N, psi, v_x, v_y, b_g, b_ax, b_ay, s_w]

``p_E, p_N`` position in a local ENU frame, ``psi`` heading (0 = East, CCW), ``v_x, v_y``
body-frame forward/left velocity (so the sideslip angle is ``beta = atan2(v_y, v_x)``), ``b_g``
yaw-rate gyro bias, ``b_ax, b_ay`` accelerometer biases and ``s_w`` the wheel-speed scale factor.

The IMU is used as the control input u = [omega_m, a_xm, a_ym]. With omega = omega_m - b_g::

    dp_E/dt = v_x cos(psi) - v_y sin(psi)
    dp_N/dt = v_x sin(psi) + v_y cos(psi)
    dpsi/dt = omega
    dv_x/dt = (a_xm - b_ax) + omega v_y        (specific force + transport term)
    dv_y/dt = (a_ym - b_ay) - omega v_x
    db/dt   = w_b,  ds_w/dt = w_s              (random walks)

All functions are vectorised over leading axes so the UKF can push every sigma point through
the same code path as the EKF mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_STATE = 9
PE, PN, PSI, VX, VY, BG, BAX, BAY, SW = range(N_STATE)
STATE_NAMES = ("p_E", "p_N", "psi", "v_x", "v_y", "b_g", "b_ax", "b_ay", "s_w")
ANGLE_STATES = (PSI,)


def wrap_angle(a: np.ndarray | float) -> np.ndarray:
    """Wrap to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class FilterNoise:
    """Noise levels the *filter* assumes (its tuning), not the simulator's truth.

    IMU densities are given as per-sample sigmas at ``imu_rate_hz`` and converted to power
    spectral densities internally, so the discretisation stays correct if ``dt`` jitters.
    ``model_*`` terms absorb what the planar model cannot explain (road grade, roll, the OXTS
    channels' own noise, a small lever-arm/latency drift between the GNSS position and the
    integrated velocity). They were tuned on drive 0033 so that ANEES sits inside its chi-square
    bounds; see the README for the before/after.
    """

    imu_rate_hz: float = 100.0
    gyro: float = 0.004
    accel: float = 0.05
    gyro_bias_rw: float = 2e-5
    accel_bias_rw: float = 2e-4
    wheel_scale_rw: float = 1e-5
    model_psi: float = 3e-3  # rad/sqrt(s)
    model_vx: float = 0.03  # m/s/sqrt(s)
    model_vy: float = 0.10  # m/s/sqrt(s)
    model_pos: float = 0.20  # m/sqrt(s)
    gps_pos: float = 1.5
    gps_vel: float = 0.10
    wheel: float = 0.05

    def r_gps(self) -> np.ndarray:
        return np.diag([self.gps_pos**2] * 2 + [self.gps_vel**2] * 2)

    def r_wheel(self) -> np.ndarray:
        return np.array([[self.wheel**2]])


def f_continuous(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """State derivative, vectorised: x (..., 9), u (3,) or (..., 3)."""
    psi, vx, vy = x[..., PSI], x[..., VX], x[..., VY]
    omega = u[..., 0] - x[..., BG]
    ax = u[..., 1] - x[..., BAX]
    ay = u[..., 2] - x[..., BAY]
    c, s = np.cos(psi), np.sin(psi)
    dx = np.zeros_like(x)
    dx[..., PE] = vx * c - vy * s
    dx[..., PN] = vx * s + vy * c
    dx[..., PSI] = omega
    dx[..., VX] = ax + omega * vy
    dx[..., VY] = ay - omega * vx
    return dx


def f_discrete(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """One RK2 (midpoint) step with zero-order-hold IMU input; heading is wrapped.

    RK2 keeps the position error from Euler's heading lag (which grows with speed * yaw rate)
    well below the GNSS noise at 100 Hz, while its Jacobian stays cheap and exact.
    """
    k1 = f_continuous(x, u)
    xm = x + 0.5 * dt * k1
    xn = x + dt * f_continuous(xm, u)
    xn[..., PSI] = wrap_angle(xn[..., PSI])
    return xn


def jacobian_continuous(x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A = df/dx (9x9) and B = df/du (9x3) of :func:`f_continuous` at a single state."""
    psi, vx, vy = x[PSI], x[VX], x[VY]
    omega = u[0] - x[BG]
    c, s = np.cos(psi), np.sin(psi)
    a = np.zeros((N_STATE, N_STATE))
    a[PE, PSI] = -vx * s - vy * c
    a[PE, VX] = c
    a[PE, VY] = -s
    a[PN, PSI] = vx * c - vy * s
    a[PN, VX] = s
    a[PN, VY] = c
    a[PSI, BG] = -1.0
    a[VX, VY] = omega
    a[VX, BG] = -vy
    a[VX, BAX] = -1.0
    a[VY, VX] = -omega
    a[VY, BG] = vx
    a[VY, BAY] = -1.0
    b = np.zeros((N_STATE, 3))
    b[PSI, 0] = 1.0
    b[VX, 0] = vy
    b[VX, 1] = 1.0
    b[VY, 0] = -vx
    b[VY, 2] = 1.0
    return a, b


def jacobian_discrete(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Exact Jacobian of the RK2 step: F = I + dt A(x_m) (I + dt/2 A(x))."""
    a1, _ = jacobian_continuous(x, u)
    xm = x + 0.5 * dt * f_continuous(x, u)
    am, _ = jacobian_continuous(xm, u)
    eye = np.eye(N_STATE)
    return eye + dt * am @ (eye + 0.5 * dt * a1)


def process_noise(x: np.ndarray, u: np.ndarray, dt: float, noise: FilterNoise) -> np.ndarray:
    """Discrete Q_k = B S_u B^T dt + diag(q_model, q_bias) dt (first-order Van Loan)."""
    _, b = jacobian_continuous(x, u)
    to_psd = 1.0 / noise.imu_rate_hz  # sigma^2 per sample at rate r -> PSD sigma^2 / r
    s_u = np.diag([noise.gyro**2, noise.accel**2, noise.accel**2]) * to_psd
    q = b @ s_u @ b.T
    q[PE, PE] += noise.model_pos**2
    q[PN, PN] += noise.model_pos**2
    q[PSI, PSI] += noise.model_psi**2
    q[VX, VX] += noise.model_vx**2
    q[VY, VY] += noise.model_vy**2
    q[BG, BG] += noise.gyro_bias_rw**2
    q[BAX, BAX] += noise.accel_bias_rw**2
    q[BAY, BAY] += noise.accel_bias_rw**2
    q[SW, SW] += noise.wheel_scale_rw**2
    return q * dt


# ---------------------------------------------------------------- observation models
def h_gps(x: np.ndarray) -> np.ndarray:
    """GNSS: ENU position and Doppler velocity, (..., 4)."""
    c, s = np.cos(x[..., PSI]), np.sin(x[..., PSI])
    vx, vy = x[..., VX], x[..., VY]
    return np.stack([x[..., PE], x[..., PN], vx * c - vy * s, vx * s + vy * c], axis=-1)


def H_gps(x: np.ndarray) -> np.ndarray:
    c, s = np.cos(x[PSI]), np.sin(x[PSI])
    vx, vy = x[VX], x[VY]
    h = np.zeros((4, N_STATE))
    h[0, PE] = 1.0
    h[1, PN] = 1.0
    h[2, PSI] = -vx * s - vy * c
    h[2, VX] = c
    h[2, VY] = -s
    h[3, PSI] = vx * c - vy * s
    h[3, VX] = s
    h[3, VY] = c
    return h


def h_wheel(x: np.ndarray) -> np.ndarray:
    """Wheel speed: scale factor times longitudinal speed, (..., 1)."""
    return (x[..., SW] * x[..., VX])[..., None]


def H_wheel(x: np.ndarray) -> np.ndarray:
    h = np.zeros((1, N_STATE))
    h[0, VX] = x[SW]
    h[0, SW] = x[VX]
    return h
