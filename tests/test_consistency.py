"""Statistical tests on synthetic data where the model is exact.

If the filter equations are right and the tuning matches the simulator, the average NEES must
sit near the state dimension and the NIS near the measurement dimension.
"""

import numpy as np
import pytest

from statefusion import model as m
from statefusion.experiments import anees_bounds, monte_carlo
from statefusion.runner import nees, rmse, run_filter, truth_matrix
from statefusion.sensors import SensorSpec, simulate

EXACT = m.FilterNoise(model_psi=1e-4, model_vx=1e-3, model_vy=1e-3, model_pos=1e-3)


@pytest.fixture(scope="module")
def mc(track):  # type: ignore[no-untyped-def]
    return monte_carlo(track, "synthetic", noise=EXACT, runs=6, seed=11)


def test_anees_close_to_state_dimension(mc) -> None:  # type: ignore[no-untyped-def]
    for name in ("ekf", "ukf"):
        an = float(np.nanmean(mc.anees(name)))
        assert 0.6 * m.N_STATE < an < 1.6 * m.N_STATE, (name, an)


def test_nis_matches_measurement_dimension(mc) -> None:  # type: ignore[no-untyped-def]
    for name in ("ekf", "ukf"):
        assert np.mean(mc.nis_gps[name]) == pytest.approx(4.0, rel=0.15)
        assert np.mean(mc.nis_wheel[name]) == pytest.approx(1.0, rel=0.15)


def test_rts_smoother_beats_filter(mc) -> None:  # type: ignore[no-untyped-def]
    pos = {k: np.mean([r["pos"] for r in v]) for k, v in mc.rmse.items()}
    assert pos["ekf+rts"] < 0.8 * pos["ekf"]


def test_fusion_beats_raw_gnss(track) -> None:  # type: ignore[no-untyped-def]
    spec = SensorSpec()
    meas = simulate(track, spec, seed=3)
    run = run_filter("ekf", meas, EXACT)
    assert rmse(run, truth_matrix(track, meas))["pos"] < 0.3 * spec.gps_pos_noise


def test_summary_rows(mc) -> None:  # type: ignore[no-untyped-def]
    rows = mc.summary()
    assert {r["filter"] for r in rows} == {"ekf", "ukf", "ekf+rts"}
    assert all(0.0 <= r["anees_in_bounds"] <= 1.0 for r in rows)


def test_anees_bounds_contain_dimension() -> None:
    lo, hi = anees_bounds(9, 50)
    assert lo < 9 < hi
    lo1, hi1 = anees_bounds(9, 5)
    assert hi1 - lo1 > hi - lo  # more runs, tighter band


def test_nees_is_nan_before_initialisation(track) -> None:  # type: ignore[no-untyped-def]
    meas = simulate(track, SensorSpec(), seed=0)
    run = run_filter("ukf", meas)
    v = nees(run, truth_matrix(track, meas))
    assert np.isnan(v[: run.start]).all() and np.isfinite(v[run.start :]).all()
