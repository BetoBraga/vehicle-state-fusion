"""Extended and Unscented Kalman filters over the planar model, plus an RTS smoother.

Both filters share the same discrete model, process noise and observation models, so any
difference in the results comes from how each one propagates uncertainty through the
non-linearities (first-order Taylor expansion vs. unscented transform).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from statefusion import model as m


@dataclass(frozen=True)
class Observation:
    name: str
    h: Callable[[np.ndarray], np.ndarray]
    jac: Callable[[np.ndarray], np.ndarray]
    r: np.ndarray


def observations(noise: m.FilterNoise) -> dict[str, Observation]:
    return {
        "gps": Observation("gps", m.h_gps, m.H_gps, noise.r_gps()),
        "wheel": Observation("wheel", m.h_wheel, m.H_wheel, noise.r_wheel()),
    }


@dataclass
class UpdateInfo:
    innovation: np.ndarray
    s: np.ndarray
    nis: float
    accepted: bool = True


def _symmetrise(p: np.ndarray) -> np.ndarray:
    return 0.5 * (p + p.T)


def _nis(nu: np.ndarray, s: np.ndarray) -> float:
    return float(nu @ np.linalg.solve(s, nu))


@dataclass
class KalmanBase:
    x: np.ndarray
    p: np.ndarray
    noise: m.FilterNoise
    gate: float | None = None  # chi-square innovation gate on NIS; None = accept everything
    obs: dict[str, Observation] = field(init=False)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float).copy()
        self.p = np.asarray(self.p, dtype=float).copy()
        self.obs = observations(self.noise)

    def predict(self, u: np.ndarray, dt: float) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def update(self, z: np.ndarray, sensor: str) -> UpdateInfo:  # pragma: no cover
        raise NotImplementedError


class EKF(KalmanBase):
    """EKF with exact RK2 Jacobians and a Joseph-form covariance update."""

    last_f: np.ndarray

    def predict(self, u: np.ndarray, dt: float) -> None:
        f = m.jacobian_discrete(self.x, u, dt)
        q = m.process_noise(self.x, u, dt, self.noise)
        self.x = m.f_discrete(self.x, u, dt)
        self.p = _symmetrise(f @ self.p @ f.T + q)
        self.last_f = f

    def update(self, z: np.ndarray, sensor: str) -> UpdateInfo:
        ob = self.obs[sensor]
        h = ob.jac(self.x)
        nu = z - ob.h(self.x)
        s = h @ self.p @ h.T + ob.r
        nis = _nis(nu, s)
        if self.gate is not None and nis > self.gate:
            return UpdateInfo(nu, s, nis, accepted=False)
        k = np.linalg.solve(s, h @ self.p).T  # P H^T S^-1 (S symmetric)
        self.x = self.x + k @ nu
        self.x[m.PSI] = m.wrap_angle(self.x[m.PSI])
        i_kh = np.eye(m.N_STATE) - k @ h
        self.p = _symmetrise(i_kh @ self.p @ i_kh.T + k @ ob.r @ k.T)
        return UpdateInfo(nu, s, nis)


@dataclass(frozen=True)
class SigmaPoints:
    """Van der Merwe scaled sigma points (2n + 1)."""

    n: int
    alpha: float = 0.5
    beta: float = 2.0
    kappa: float = 0.0

    @property
    def lam(self) -> float:
        return self.alpha**2 * (self.n + self.kappa) - self.n

    def weights(self) -> tuple[np.ndarray, np.ndarray]:
        lam, n = self.lam, self.n
        wm = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)))
        wc = wm.copy()
        wm[0] = lam / (n + lam)
        wc[0] = wm[0] + 1.0 - self.alpha**2 + self.beta
        return wm, wc

    def points(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        sqrt = _robust_cholesky((self.n + self.lam) * p)
        pts = np.empty((2 * self.n + 1, self.n))
        pts[0] = x
        pts[1 : self.n + 1] = x + sqrt.T
        pts[self.n + 1 :] = x - sqrt.T
        return pts


def _robust_cholesky(a: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor, adding diagonal jitter if round-off broke positive definiteness."""
    jitter = 0.0
    for _ in range(8):
        try:
            return np.linalg.cholesky(a + jitter * np.eye(len(a)))
        except np.linalg.LinAlgError:
            jitter = max(1e-12, 10 * jitter) if jitter else 1e-12 * np.trace(a) / len(a) + 1e-12
    raise np.linalg.LinAlgError("covariance is not positive definite")


def _state_mean(pts: np.ndarray, wm: np.ndarray) -> np.ndarray:
    """Weighted mean with a circular mean for the heading."""
    mean = wm @ pts
    for i in m.ANGLE_STATES:
        mean[i] = np.arctan2(wm @ np.sin(pts[:, i]), wm @ np.cos(pts[:, i]))
    return mean


def _state_residual(pts: np.ndarray, mean: np.ndarray) -> np.ndarray:
    d = pts - mean
    for i in m.ANGLE_STATES:
        d[..., i] = m.wrap_angle(d[..., i])
    return d


class UKF(KalmanBase):
    """Additive-noise UKF; sigma points are redrawn before each update (standard form)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sp = SigmaPoints(m.N_STATE)
        self.wm, self.wc = self.sp.weights()

    def predict(self, u: np.ndarray, dt: float) -> None:
        q = m.process_noise(self.x, u, dt, self.noise)
        pts = m.f_discrete(self.sp.points(self.x, self.p), u, dt)
        x = _state_mean(pts, self.wm)
        d = _state_residual(pts, x)
        self.x = x
        self.p = _symmetrise((d.T * self.wc) @ d + q)

    def update(self, z: np.ndarray, sensor: str) -> UpdateInfo:
        ob = self.obs[sensor]
        pts = self.sp.points(self.x, self.p)
        zs = ob.h(pts)
        z_hat = self.wm @ zs
        dz = zs - z_hat
        dx = _state_residual(pts, self.x)
        s = (dz.T * self.wc) @ dz + ob.r
        pxz = (dx.T * self.wc) @ dz
        nu = z - z_hat
        nis = _nis(nu, s)
        if self.gate is not None and nis > self.gate:
            return UpdateInfo(nu, s, nis, accepted=False)
        k = np.linalg.solve(s, pxz.T).T
        self.x = self.x + k @ nu
        self.x[m.PSI] = m.wrap_angle(self.x[m.PSI])
        self.p = _symmetrise(self.p - k @ s @ k.T)
        return UpdateInfo(nu, s, nis)


def rts_smooth(
    xf: np.ndarray, pf: np.ndarray, xp: np.ndarray, pp: np.ndarray, fs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel smoother over an EKF pass.

    ``xf/pf[k]``: filtered estimate after all updates at k. ``xp/pp[k]``: prediction for k made
    from k-1 (index 0 unused). ``fs[k]``: Jacobian used for the k-1 -> k prediction.
    """
    xs, ps = xf.copy(), pf.copy()
    for k in range(len(xf) - 2, -1, -1):
        c = np.linalg.solve(pp[k + 1], fs[k + 1] @ pf[k]).T  # P_f F^T P_p^-1
        dx = xs[k + 1] - xp[k + 1]
        dx[m.PSI] = m.wrap_angle(dx[m.PSI])
        xs[k] = xf[k] + c @ dx
        xs[k, m.PSI] = m.wrap_angle(xs[k, m.PSI])
        ps[k] = _symmetrise(pf[k] + c @ (ps[k + 1] - pp[k + 1]) @ c.T)
    return xs, ps
