"""Monte Carlo experiments: accuracy, consistency (NEES/NIS) and robustness of EKF vs UKF."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy import stats

from statefusion import model as m
from statefusion.data import GroundTruth
from statefusion.runner import (
    FILTERS,
    Run,
    errors,
    filter_loop,
    nees,
    rmse,
    run_filter,
    truth_matrix,
)
from statefusion.sensors import SensorSpec, simulate


def anees_bounds(dof: int, runs: int, conf: float = 0.95) -> tuple[float, float]:
    """Two-sided bounds of the average NEES over ``runs`` independent runs (Bar-Shalom)."""
    a = (1.0 - conf) / 2.0
    return (
        float(stats.chi2.ppf(a, dof * runs) / runs),
        float(stats.chi2.ppf(1.0 - a, dof * runs) / runs),
    )


@dataclass
class MonteCarlo:
    """Results of ``runs`` noise realisations for each filter on one scenario."""

    scenario: str
    t: np.ndarray
    runs: int
    rmse: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    nees: dict[str, np.ndarray] = field(default_factory=dict)  # (runs, N), full state
    nees_pos: dict[str, np.ndarray] = field(default_factory=dict)
    pos_err: dict[str, np.ndarray] = field(default_factory=dict)  # (runs, N) horizontal error, m
    pos_sd: dict[str, np.ndarray] = field(default_factory=dict)  # (runs, N) filter 1-sigma, m
    nees_state: dict[str, np.ndarray] = field(default_factory=dict)  # (runs, 9) time-averaged
    nis_gps: dict[str, list[float]] = field(default_factory=dict)
    nis_wheel: dict[str, list[float]] = field(default_factory=dict)
    runtime_us_per_step: dict[str, float] = field(default_factory=dict)
    example: dict[str, Run] = field(default_factory=dict)  # first realisation, for plots
    example_truth: np.ndarray | None = None

    def anees(self, name: str, settle_s: float = 10.0) -> np.ndarray:
        """Average NEES over runs at each time (after the settling period)."""
        mask = self.t >= self.t[0] + settle_s
        return np.nanmean(self.nees[name][:, mask], axis=0)

    def summary(self) -> list[dict[str, object]]:
        lo, hi = anees_bounds(m.N_STATE, self.runs)
        rows: list[dict[str, object]] = []
        for name, per_run in self.rmse.items():
            an = self.anees(name)
            ok = ~np.isnan(an)
            row: dict[str, object] = {"scenario": self.scenario, "filter": name}
            for key in ("pos", "psi", "v_x", "v_y", "beta_deg", "b_g", "s_w"):
                vals = np.array([r[key] for r in per_run])
                if key == "psi":
                    vals = np.degrees(vals)
                    key = "psi_deg"
                row[key] = float(vals.mean())
            row["anees"] = float(np.nanmean(an))
            row.update(
                {
                    f"nees_{s}": float(v)
                    for s, v in zip(m.STATE_NAMES, self.nees_state[name].mean(0), strict=True)
                }
            )
            row["anees_in_bounds"] = float(np.mean((an[ok] >= lo) & (an[ok] <= hi)))
            if self.nis_gps.get(name):
                row["nis_gps"] = float(np.mean(self.nis_gps[name]))
            row["nis_wheel"] = float(np.mean(self.nis_wheel[name]))
            row["us_per_step"] = self.runtime_us_per_step[name]
            rows.append(row)
        return rows


def _one_realisation(
    gt: GroundTruth,
    spec: SensorSpec,
    noise: m.FilterNoise,
    jobs: list[tuple[str, bool]],
    seed: int,
    keep_runs: bool,
) -> dict[str, dict[str, Any]]:
    """Simulate one set of sensor errors and score every filter on it."""
    meas = simulate(gt, spec, seed=seed)
    truth = truth_matrix(gt, meas)
    out: dict[str, dict[str, Any]] = {}
    for fname, sm in jobs:
        run = run_filter(fname, meas, noise, smooth=sm)
        e = errors(run, truth)
        settled = gt.t >= gt.t[run.start] + 10.0
        out[run.name] = {
            "rmse": rmse(run, truth),
            "nees": nees(run, truth),
            "nees_pos": nees(run, truth, (m.PE, m.PN)),
            "nees_state": [np.nanmean(nees(run, truth, (j,))[settled]) for j in range(m.N_STATE)],
            "pos_err": np.hypot(e[:, m.PE], e[:, m.PN]),
            "pos_sd": np.sqrt(run.p[:, m.PE, m.PE] + run.p[:, m.PN, m.PN]),
            "nis_gps": [v for _, v in run.nis["gps"]],
            "nis_wheel": [v for _, v in run.nis["wheel"]],
            "us": 1e6 * run.runtime_s / (len(gt) - run.start),
            "run": run if keep_runs else None,
            "truth": truth if keep_runs else None,
        }
    return out


def monte_carlo(
    gt: GroundTruth,
    scenario: str,
    spec: SensorSpec | None = None,
    noise: m.FilterNoise | None = None,
    runs: int = 50,
    filters: tuple[str, ...] = ("ekf", "ukf"),
    smooth: bool = True,
    seed: int = 0,
    workers: int = 1,
) -> MonteCarlo:
    """``runs`` independent sensor-error realisations (seeds ``seed..seed+runs-1``).

    Realisation ``i`` uses the same seed for every filter, so the comparison is paired. With
    ``workers > 1`` the realisations run in a process pool; results do not depend on it.
    """
    spec = spec or SensorSpec()
    noise = noise or m.FilterNoise(gps_pos=spec.gps_pos_noise, gps_vel=spec.gps_vel_noise)
    jobs = [(f, False) for f in filters] + ([("ekf", True)] if smooth else [])
    args = [(gt, spec, noise, jobs, seed + i, i == 0) for i in range(runs)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_one_realisation, *zip(*args, strict=True)))
    else:
        results = [_one_realisation(*a) for a in args]

    mc = MonteCarlo(scenario, gt.t, runs)
    n = len(gt)
    for i, res in enumerate(results):
        for name, r in res.items():
            mc.rmse.setdefault(name, []).append(r["rmse"])
            for key in ("nees", "nees_pos", "pos_err", "pos_sd"):
                getattr(mc, key).setdefault(name, np.full((runs, n), np.nan))[i] = r[key]
            mc.nees_state.setdefault(name, np.zeros((runs, m.N_STATE)))[i] = r["nees_state"]
            mc.nis_gps.setdefault(name, []).extend(r["nis_gps"])
            mc.nis_wheel.setdefault(name, []).extend(r["nis_wheel"])
            mc.runtime_us_per_step[name] = mc.runtime_us_per_step.get(name, 0.0) + r["us"] / runs
            if r["run"] is not None:
                mc.example[name] = r["run"]
                mc.example_truth = r["truth"]
    return mc


# ---------------------------------------------------------------- scenarios
def outage_spec(gt: GroundTruth, length_s: float = 30.0, at_s: float | None = None) -> SensorSpec:
    start = at_s if at_s is not None else float(gt.t[0] + 0.45 * (gt.t[-1] - gt.t[0]))
    return replace(SensorSpec(), gps_outages=((start, start + length_s),))


def naive_noise() -> m.FilterNoise:
    """Q built only from the IMU datasheet: no allowance for model error."""
    return m.FilterNoise(model_psi=0.0, model_vx=0.0, model_vy=0.0, model_pos=0.0)


def heading_init_study(
    gt: GroundTruth,
    errors_deg: tuple[float, ...] = (0, 45, 90, 120, 150, 170),
    runs: int = 20,
    spec: SensorSpec | None = None,
    tol_deg: float = 5.0,
    seed: int = 1000,
) -> dict[str, np.ndarray]:
    """Initial heading error vs. convergence, with GNSS degraded to 1 Hz / 3 m / 0.5 m/s.

    Each filter is told the truth about its uncertainty (sigma_psi = initial error), which is
    the regime where the EKF's first-order linearisation of cos/sin(psi) is worst. Returns, per
    filter and initial error, the convergence time (last time |heading error| > ``tol_deg``,
    ``inf`` if it never settles) and the position RMSE over the whole window.
    """
    spec = spec or replace(SensorSpec(), gps_rate_hz=1.0, gps_pos_noise=3.0, gps_vel_noise=0.5)
    noise = m.FilterNoise(gps_pos=spec.gps_pos_noise, gps_vel=spec.gps_vel_noise)
    out: dict[str, np.ndarray] = {"errors_deg": np.asarray(errors_deg, dtype=float)}
    for fname, cls in FILTERS.items():
        conv = np.zeros((len(errors_deg), runs))
        pos = np.zeros((len(errors_deg), runs))
        for a, err in enumerate(errors_deg):
            for r in range(runs):
                meas = simulate(gt, spec, seed=seed + r)
                truth = truth_matrix(gt, meas)
                k0 = int(meas.gps_idx[0])
                sign = 1.0 if r % 2 == 0 else -1.0
                x0 = truth[k0].copy()
                x0[[m.PE, m.PN]] = meas.gps[0, :2]
                x0[m.PSI] = m.wrap_angle(x0[m.PSI] + sign * np.radians(err))
                x0[m.BG :] = [0.0, 0.0, 0.0, 1.0]
                sig = max(np.radians(err), np.radians(3.0))
                p0 = np.diag([9.0, 9.0, sig**2, 0.25, 0.25, 1e-4, 0.04, 0.04, 0.0025])
                xs = filter_loop(cls(x0, p0, noise), meas, k0).x[k0:]
                e = xs - truth[k0:]
                e_psi = np.degrees(np.abs(m.wrap_angle(e[:, m.PSI])))
                bad = np.nonzero(e_psi > tol_deg)[0]
                t = meas.t[k0:] - meas.t[k0]
                if len(bad) == 0:
                    conv[a, r] = 0.0
                elif bad[-1] >= len(t) - 1 - int(5 * spec.imu_rate_hz):  # still off at the end
                    conv[a, r] = np.inf
                else:
                    conv[a, r] = t[bad[-1] + 1]
                pos[a, r] = np.sqrt(np.mean(e[:, m.PE] ** 2 + e[:, m.PN] ** 2))
        out[f"{fname}_conv_s"] = conv
        out[f"{fname}_pos_rmse"] = pos
    return out
