"""Run a filter over a drive and score it against the ground truth."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from statefusion import model as m
from statefusion.data import GroundTruth
from statefusion.filters import EKF, UKF, KalmanBase, rts_smooth
from statefusion.sensors import Measurements

FILTERS: dict[str, type[KalmanBase]] = {"ekf": EKF, "ukf": UKF}


@dataclass
class Run:
    name: str
    t: np.ndarray
    x: np.ndarray  # (N, 9)
    p: np.ndarray  # (N, 9, 9)
    nis: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    runtime_s: float = 0.0
    start: int = 0  # first sample the filter was initialised at


def truth_matrix(gt: GroundTruth, meas: Measurements) -> np.ndarray:
    return np.column_stack([gt.px, gt.py, gt.yaw, gt.vx, gt.vy, meas.bias])


def initial_state(
    meas: Measurements, noise: m.FilterNoise, min_speed: float = 2.0
) -> tuple[int, np.ndarray, np.ndarray]:
    """Initialise from the first moving GNSS fix: Doppler gives speed and course over ground.

    Fixes slower than ``min_speed`` are skipped because the course (and hence the heading) is
    unobservable at standstill; a production system would use a magnetometer or dual antenna.
    """
    speeds = np.hypot(meas.gps[:, 2], meas.gps[:, 3])
    moving = np.nonzero(speeds >= min_speed)[0]
    if len(moving) == 0:
        raise ValueError("the vehicle never moves; heading is unobservable from GNSS")
    j = int(moving[0])
    k0 = int(meas.gps_idx[j])
    pe, pn, ve, vn = meas.gps[j]
    speed = float(speeds[j])
    x0 = np.array([pe, pn, np.arctan2(vn, ve), speed, 0.0, 0.0, 0.0, 0.0, 1.0])
    sig_psi = np.hypot(noise.gps_vel / speed, 0.05)  # course noise + typical sideslip
    p0 = np.diag(
        [
            noise.gps_pos**2,
            noise.gps_pos**2,
            sig_psi**2,
            0.3**2,
            0.3**2,
            0.01**2,
            0.2**2,
            0.2**2,
            0.05**2,
        ]
    )
    return k0, x0, p0


def run_filter(
    name: str,
    meas: Measurements,
    noise: m.FilterNoise | None = None,
    smooth: bool = False,
    gate: float | None = None,
) -> Run:
    """Initialise from the first GNSS fix and run ``name`` ("ekf"/"ukf") over the drive."""
    noise = noise or m.FilterNoise()
    k0, x0, p0 = initial_state(meas, noise)
    filt = FILTERS[name](x0, p0, noise, gate=gate)
    run = filter_loop(filt, meas, k0, smooth=smooth and isinstance(filt, EKF))
    run.name = f"{name}+rts" if smooth and name == "ekf" else name
    return run


def filter_loop(filt: KalmanBase, meas: Measurements, k0: int, smooth: bool = False) -> Run:
    """Propagate with every IMU sample from ``k0`` and fuse wheel/GNSS where they arrive.

    With ``smooth=True`` (EKF only) the predictions and Jacobians are kept and a
    Rauch-Tung-Striebel backward pass replaces the filtered estimates.
    """
    n = len(meas.t)
    xs = np.full((n, m.N_STATE), np.nan)
    ps = np.full((n, m.N_STATE, m.N_STATE), np.nan)
    if smooth:
        xp, pp, fs = np.zeros_like(xs), np.zeros_like(ps), np.zeros_like(ps)

    gps_at = {int(k): i for i, k in enumerate(meas.gps_idx)}
    wheel_at = {int(k): i for i, k in enumerate(meas.wheel_idx)}
    nis: dict[str, list[tuple[int, float]]] = {"gps": [], "wheel": []}

    tic = time.perf_counter()
    for k in range(k0, n):
        if k > k0:
            filt.predict(meas.imu[k - 1], float(meas.t[k] - meas.t[k - 1]))
            if smooth:
                xp[k], pp[k], fs[k] = filt.x, filt.p, filt.last_f  # type: ignore[attr-defined]
        if k in wheel_at:
            info = filt.update(np.array([meas.wheel[wheel_at[k]]]), "wheel")
            nis["wheel"].append((k, info.nis))
        if k in gps_at and k > k0:  # the first fix was used for initialisation
            info = filt.update(meas.gps[gps_at[k]], "gps")
            nis["gps"].append((k, info.nis))
        xs[k], ps[k] = filt.x, filt.p
    runtime = time.perf_counter() - tic

    if smooth:
        xs[k0:], ps[k0:] = rts_smooth(xs[k0:], ps[k0:], xp[k0:], pp[k0:], fs[k0:])
    return Run(type(filt).__name__.lower(), meas.t, xs, ps, nis, runtime, k0)


# ---------------------------------------------------------------- scoring
def errors(run: Run, truth: np.ndarray) -> np.ndarray:
    e = run.x - truth
    e[:, m.PSI] = m.wrap_angle(e[:, m.PSI])
    return e


def nees(run: Run, truth: np.ndarray, states: tuple[int, ...] | None = None) -> np.ndarray:
    """Normalised estimation error squared per sample (NaN before initialisation)."""
    idx = np.arange(m.N_STATE) if states is None else np.asarray(states)
    e = errors(run, truth)[:, idx]
    out = np.full(len(e), np.nan)
    ok = ~np.isnan(e).any(axis=1)
    p = run.p[ok][:, idx][:, :, idx]
    out[ok] = np.einsum("ki,ki->k", e[ok], np.linalg.solve(p, e[ok][..., None])[..., 0])
    return out


def rmse(run: Run, truth: np.ndarray, settle_s: float = 10.0) -> dict[str, float]:
    """RMSE per state after a settling period, plus planar position and sideslip."""
    e = errors(run, truth)
    mask = run.t >= run.t[run.start] + settle_s
    e = e[mask]
    out = {name: float(np.sqrt(np.mean(e[:, i] ** 2))) for i, name in enumerate(m.STATE_NAMES)}
    out["pos"] = float(np.sqrt(np.mean(e[:, m.PE] ** 2 + e[:, m.PN] ** 2)))
    moving = mask[mask] & (truth[mask, m.VX] > 3.0)  # sideslip is ill-defined near standstill
    beta_hat = np.arctan2(run.x[mask, m.VY], run.x[mask, m.VX])[moving]
    beta = np.arctan2(truth[mask, m.VY], truth[mask, m.VX])[moving]
    out["beta_deg"] = float(np.degrees(np.sqrt(np.mean((beta_hat - beta) ** 2))))
    return out
