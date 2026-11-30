import numpy as np

from statefusion.experiments import heading_init_study, monte_carlo, naive_noise, outage_spec
from statefusion.runner import errors, run_filter, truth_matrix
from statefusion.sensors import simulate


def test_outage_removes_fixes_and_error_grows(kitti) -> None:  # type: ignore[no-untyped-def]
    spec = outage_spec(kitti, length_s=15.0, at_s=20.0)
    meas = simulate(kitti, spec, seed=0)
    tt = meas.t[meas.gps_idx]
    assert not ((tt >= 20.0) & (tt < 35.0)).any()
    run = run_filter("ekf", meas)
    e = errors(run, truth_matrix(kitti, meas))
    pos = np.hypot(e[:, 0], e[:, 1])
    sd = np.sqrt(run.p[:, 0, 0] + run.p[:, 1, 1])
    k_in, k_end = np.searchsorted(meas.t, [20.5, 34.9])
    assert sd[k_end] > 3 * sd[k_in]  # the filter knows it is drifting
    assert pos[k_end] < 3 * sd[k_end]  # ... and the drift stays inside its own 3 sigma


def test_kitti_monte_carlo_runs_and_naive_is_overconfident(kitti) -> None:  # type: ignore[no-untyped-def]
    tuned = monte_carlo(kitti, "tuned", runs=2, smooth=False)
    naive = monte_carlo(kitti, "naive", noise=naive_noise(), runs=2, smooth=False)
    assert np.nanmean(naive.anees("ekf")) > 3 * np.nanmean(tuned.anees("ekf"))
    assert tuned.summary()[0]["pos"] < 1.0


def test_heading_study_shapes(track) -> None:  # type: ignore[no-untyped-def]
    out = heading_init_study(track.slice(0, 15), errors_deg=(0, 45), runs=2)
    assert out["ekf_conv_s"].shape == (2, 2)
    assert np.isfinite(out["ukf_pos_rmse"]).all()
    assert out["ekf_conv_s"][0].max() < 1.0  # no initial error: converged from the start
