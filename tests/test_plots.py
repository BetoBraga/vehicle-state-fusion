from pathlib import Path

import pytest

from statefusion import plots
from statefusion.experiments import heading_init_study, monte_carlo, outage_spec
from statefusion.sensors import simulate


@pytest.fixture(scope="module")
def small(track):  # type: ignore[no-untyped-def]
    gt = track.slice(0, 20)
    spec = outage_spec(gt, length_s=5.0, at_s=10.0)
    return gt, spec, monte_carlo(gt, "small", spec=spec, runs=2)


def test_all_figures_render(small, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    gt, spec, mc = small
    truth = mc.example_truth
    meas = simulate(gt, spec, seed=0)
    ex = mc.example
    out = [
        plots.trajectory(truth, {"ekf": ex["ekf"], "ukf": ex["ukf"]}, meas, tmp_path / "a.png"),
        plots.error_envelopes(ex["ekf"], truth, tmp_path / "b.png", "t", spec.gps_outages),
        plots.sideslip(ex, truth, tmp_path / "c.png"),
        plots.nees_plot({"x": mc}, tmp_path / "d.png", settle_s=2.0),
        plots.nis_hist(mc, tmp_path / "e.png"),
        plots.outage_growth(mc, tmp_path / "f.png", spec.gps_outages[0]),
        plots.heading_init(
            heading_init_study(gt.slice(0, 8), errors_deg=(0, 90), runs=1), tmp_path / "g.png"
        ),
    ]
    assert all(p.stat().st_size > 5_000 for p in out)
