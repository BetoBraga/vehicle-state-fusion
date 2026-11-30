"""Figures for the README (static PNG, light surface)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from statefusion import model as m
from statefusion.experiments import MonteCarlo, anees_bounds
from statefusion.runner import Run, errors
from statefusion.sensors import Measurements

# categorical slots in fixed order: EKF, UKF, EKF+RTS; truth/measurements in neutral inks
COLORS = {"ekf": "#257de0", "ukf": "#f47230", "ekf+rts": "#00b894"}
LABELS = {"ekf": "EKF", "ukf": "UKF", "ekf+rts": "EKF + RTS smoother"}
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f0f0f0"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "font.size": 9.5,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "legend.frameon": False,
            "lines.linewidth": 1.4,
        }
    )


def _save(fig: plt.Figure, out: Path) -> Path:
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def _shade_outages(ax: plt.Axes, outages: tuple[tuple[float, float], ...]) -> None:
    for a, b in outages:
        ax.axvspan(a, b, color=BAND, zorder=0, lw=0)
        ax.text(
            a,
            1.0,
            " GNSS outage",
            transform=ax.get_xaxis_transform(),
            va="top",
            ha="left",
            color=INK2,
            fontsize=8.5,
        )


def trajectory(
    truth: np.ndarray,
    runs: dict[str, Run],
    meas: Measurements,
    out: Path,
    outages: tuple[tuple[float, float], ...] = (),
) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    ax.scatter(meas.gps[:, 0], meas.gps[:, 1], s=6, color="#b3b3b3", lw=0, label="GNSS fixes")
    ax.plot(
        truth[:, m.PE],
        truth[:, m.PN],
        color=INK,
        lw=2.0,
        label="Ground truth (RTK/INS)",
    )
    for name, run in runs.items():
        ax.plot(
            run.x[:, m.PE],
            run.x[:, m.PN],
            color=COLORS[name],
            lw=1.2,
            label=LABELS[name],
        )
    for a, b in outages:
        k = (meas.t >= a) & (meas.t < b)
        ax.plot(
            truth[k, m.PE],
            truth[k, m.PN],
            color=INK,
            lw=4.5,
            alpha=0.15,
            solid_capstyle="round",
            label="Outage segment",
        )
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title("Trajectory: KITTI 2011_09_30 drive 0033, 166 s, 1.7 km")
    ax.legend(loc="best", fontsize=8.5)
    return _save(fig, out)


def error_envelopes(
    run: Run,
    truth: np.ndarray,
    out: Path,
    title: str,
    outages: tuple[tuple[float, float], ...] = (),
) -> Path:
    """Estimation error with the filter's own +/-3 sigma, for the states that matter."""
    _style()
    e = errors(run, truth)
    sd = np.sqrt(np.einsum("kii->ki", run.p))
    panels = [
        (m.PE, "East position (m)", 1.0),
        (m.PSI, "Heading (deg)", np.degrees(1.0)),
        (m.VY, "Lateral velocity (m/s)", 1.0),
        (m.BG, "Gyro bias (deg/s)", np.degrees(1.0)),
        (m.BAX, "Accel. bias x (m/s²)", 1.0),
        (m.SW, "Wheel scale (%)", 100.0),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(9, 7), sharex=True)
    col = COLORS.get(run.name, COLORS["ekf"])
    for ax, (i, label, k) in zip(axes.flat, panels, strict=True):
        _shade_outages(ax, outages)
        ax.fill_between(
            run.t,
            -3 * sd[:, i] * k,
            3 * sd[:, i] * k,
            color=col,
            alpha=0.15,
            lw=0,
            label="±3σ (filter)",
        )
        ax.plot(run.t, e[:, i] * k, color=col, lw=1.0, label="error")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel(label)
        lim = np.nanpercentile(np.abs(np.r_[3 * sd[:, i], e[:, i]] * k), 99.5) * 1.15
        ax.set_ylim(-lim, lim)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    return _save(fig, out)


def sideslip(run_by_name: dict[str, Run], truth: np.ndarray, out: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    t = next(iter(run_by_name.values())).t
    beta = np.degrees(np.arctan2(truth[:, m.VY], np.maximum(truth[:, m.VX], 0.5)))
    ax.plot(t, beta, color=INK, lw=1.8, label="Ground truth")
    for name, run in run_by_name.items():
        b = np.degrees(np.arctan2(run.x[:, m.VY], np.maximum(run.x[:, m.VX], 0.5)))
        ax.plot(t, b, color=COLORS[name], lw=1.0, label=LABELS[name])
    ax.set_ylabel("Sideslip β (deg)")
    ax.set_xlabel("Time (s)")
    ax.set_title("Sideslip angle β = atan2(v_y, v_x): never measured, only inferred")
    lo = min(np.nanmin(beta), -3.0)
    ax.set_ylim(lo - 2.5, max(np.nanmax(beta), 3.0) + 0.5)
    ax.legend(ncol=4, loc="lower right", fontsize=8.5)
    return _save(fig, out)


def nees_plot(mcs: dict[str, MonteCarlo], out: Path, settle_s: float = 10.0) -> Path:
    """ANEES over time vs. its 95 % chi-square band, one panel per tuning."""
    _style()
    fig, axes = plt.subplots(1, len(mcs), figsize=(4.6 * len(mcs), 3.4), squeeze=False)
    for ax, (label, mc) in zip(axes[0], mcs.items(), strict=True):
        lo, hi = anees_bounds(m.N_STATE, mc.runs)
        t = mc.t[mc.t >= mc.t[0] + settle_s]
        ax.axhspan(lo, hi, color=BAND, lw=0, label=f"95 % band ({mc.runs} runs)")
        ax.axhline(m.N_STATE, color=INK2, lw=0.8, ls="--")
        for name in mc.nees:
            if name == "ekf+rts":
                continue
            ax.plot(
                t,
                mc.anees(name, settle_s),
                color=COLORS[name],
                lw=1.0,
                label=LABELS[name],
            )
        ax.set_yscale("log")
        ax.set_title(label)
        ax.set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Average NEES (9 states)")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    return _save(fig, out)


def nis_hist(mc: MonteCarlo, out: Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, (sensor, dof, data) in zip(
        axes, (("GNSS", 4, mc.nis_gps), ("Wheel speed", 1, mc.nis_wheel)), strict=True
    ):
        hi = stats.chi2.ppf(0.995, dof)
        bins = np.linspace(0, hi, 40)
        for name in ("ekf", "ukf"):
            v = np.asarray(data[name])
            ax.hist(
                v[v <= hi],
                bins=bins,
                density=True,
                histtype="step",
                lw=1.4,
                color=COLORS[name],
                label=LABELS[name],
            )
        xs = np.linspace(1e-3, hi, 200)
        ax.plot(xs, stats.chi2.pdf(xs, dof), color=INK, lw=1.0, ls="--", label=f"χ²({dof})")
        ax.set_title(f"NIS, {sensor}")
        ax.set_xlabel("Normalised innovation squared")
        if dof == 1:
            ax.set_ylim(0, 1.2)
    axes[0].legend(fontsize=8)
    return _save(fig, out)


def outage_growth(mc: MonteCarlo, out: Path, outage: tuple[float, float]) -> Path:
    """Horizontal position error through a GNSS outage: Monte Carlo median and 90th percentile,
    against the median of the filter's own predicted 2-sigma."""
    _style()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    a, b = outage
    win = (mc.t >= a - 10) & (mc.t <= b + 15)
    t = mc.t[win]
    _shade_outages(ax, (outage,))
    for name in ("ekf", "ukf", "ekf+rts"):
        err = mc.pos_err[name][:, win]
        ax.plot(t, np.median(err, axis=0), color=COLORS[name], lw=1.4, label=f"{LABELS[name]}")
        ax.fill_between(
            t,
            np.percentile(err, 10, axis=0),
            np.percentile(err, 90, axis=0),
            color=COLORS[name],
            alpha=0.10,
            lw=0,
        )
    ax.plot(
        t,
        2 * np.median(mc.pos_sd["ekf"][:, win], axis=0),
        color=COLORS["ekf"],
        lw=0.9,
        ls=":",
        label="EKF predicted 2σ",
    )
    ax.set_ylabel("Horizontal position error (m)")
    ax.set_xlabel("Time (s)")
    ax.set_title(
        f"Dead reckoning on IMU + wheel speed through a {b - a:.0f} s GNSS outage "
        f"(median, 10-90 % band over {mc.runs} runs)"
    )
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    return _save(fig, out)


def heading_init(study: dict[str, np.ndarray], out: Path) -> Path:
    _style()
    errs = study["errors_deg"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for name in ("ekf", "ukf"):
        conv = study[f"{name}_conv_s"]
        fail = np.isinf(conv).mean(axis=1) * 100
        med = np.array(
            [np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan for c in conv]
        )
        axes[0].plot(errs, med, marker="o", ms=5, color=COLORS[name], label=LABELS[name])
        axes[1].plot(errs, fail, marker="o", ms=5, color=COLORS[name], label=LABELS[name])
    axes[0].set_title("Time to converge (median of converged runs)")
    axes[0].set_ylabel("Seconds until |heading error| < 5°")
    axes[1].set_title("Runs that never converge")
    axes[1].set_ylabel("% of runs")
    axes[1].set_ylim(-5, 105)
    for ax in axes:
        ax.set_xlabel("Initial heading error (deg)")
        ax.set_xticks(errs)
    axes[1].legend(fontsize=8.5, loc="upper left")
    return _save(fig, out)
