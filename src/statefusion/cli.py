"""Command line: download KITTI OXTS logs and reproduce every number and figure in the README.

statefusion download 2011_09_30_drive_0033 --dest raw/
statefusion prepare raw/2011_09_30/2011_09_30_drive_0033_extract/oxts data/0033.csv.gz
statefusion report --runs 50 --out docs
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from statefusion import plots
from statefusion.data import (
    download_oxts,
    ground_truth_from_oxts,
    load_oxts_dir,
    load_processed,
    save_processed,
)
from statefusion.experiments import (
    heading_init_study,
    monte_carlo,
    naive_noise,
    outage_spec,
)
from statefusion.sensors import SensorSpec, simulate

DATA = Path(__file__).resolve().parents[2] / "data"
DRIVES = {
    "0033": DATA / "2011_09_30_drive_0033_oxts.csv.gz",
    "0027": DATA / "2011_09_30_drive_0027_oxts.csv.gz",
}


def _table(rows: list[dict[str, object]]) -> str:
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = [f"{v:.3g}" if isinstance(v, float) else str(v) for v in r.values()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(runs: int, out: Path, heading_runs: int = 20, workers: int = 1) -> dict[str, object]:
    out.mkdir(parents=True, exist_ok=True)
    fig = out / "figures"
    fig.mkdir(exist_ok=True)
    gt = ground_truth_from_oxts(load_processed(DRIVES["0033"]))
    results: dict[str, object] = {}

    print("[1/5] nominal Monte Carlo, drive 0033")
    nominal = monte_carlo(gt, "0033 nominal", runs=runs, workers=workers)
    print("[2/5] naive tuning")
    naive = monte_carlo(
        gt, "0033 naive Q", noise=naive_noise(), runs=runs, smooth=False, workers=workers
    )
    print("[3/5] 30 s GNSS outage")
    spec = outage_spec(gt, 30.0)
    outage = monte_carlo(gt, "0033 30 s outage", spec=spec, runs=runs, workers=workers)
    print("[4/5] second drive (0027), same tuning")
    gt27 = ground_truth_from_oxts(load_processed(DRIVES["0027"]))
    other = monte_carlo(gt27, "0027 nominal", runs=runs, workers=workers)
    print("[5/5] heading initialisation study")
    study = heading_init_study(gt.slice(0.0, 60.0), runs=heading_runs)

    rows = [r for mc in (nominal, naive, outage, other) for r in mc.summary()]
    a, b = spec.gps_outages[0]
    end = int(np.searchsorted(outage.t, b)) - 1  # last sample inside the outage
    results["outage_end_error_m"] = {
        name: {
            "median": float(np.median(err[:, end])),
            "p90": float(np.percentile(err[:, end], 90)),
            "filter_1sigma_median": float(np.median(outage.pos_sd[name][:, end])),
        }
        for name, err in outage.pos_err.items()
    }
    results["summary"] = rows
    results["heading_init"] = {
        key: np.where(np.isinf(v), -1.0, v).tolist() for key, v in study.items()
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "results.md").write_text(_table(rows) + "\n")
    print(_table(rows))

    ex = nominal.example
    truth = nominal.example_truth
    assert truth is not None
    meas = simulate(gt, SensorSpec(), seed=0)  # the same realisation as nominal.example
    plots.trajectory(truth, {"ekf": ex["ekf"], "ukf": ex["ukf"]}, meas, fig / "trajectory.png")
    plots.error_envelopes(
        ex["ekf"],
        truth,
        fig / "errors_ekf.png",
        "EKF estimation error vs. its own ±3σ (drive 0033, one realisation)",
    )
    plots.sideslip(
        {"ekf": ex["ekf"], "ukf": ex["ukf"], "ekf+rts": ex["ekf+rts"]}, truth, fig / "sideslip.png"
    )
    plots.nees_plot(
        {"Tuned Q (model-error terms)": nominal, "Naive Q (datasheet only)": naive},
        fig / "nees.png",
    )
    plots.nis_hist(nominal, fig / "nis.png")
    plots.outage_growth(outage, fig / "outage.png", (a, b))
    assert outage.example_truth is not None
    plots.error_envelopes(
        outage.example["ekf"],
        outage.example_truth,
        fig / "errors_outage.png",
        "EKF error through a 30 s GNSS outage",
        outages=spec.gps_outages,
    )
    plots.heading_init(study, fig / "heading_init.png")
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="statefusion", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="fetch only the OXTS files of a KITTI raw drive")
    d.add_argument("drive")
    d.add_argument("--dest", type=Path, default=Path("raw"))
    p = sub.add_parser("prepare", help="convert an oxts/ folder into a compact .csv.gz")
    p.add_argument("oxts_dir", type=Path)
    p.add_argument("out", type=Path)
    r = sub.add_parser("report", help="run all experiments and write figures + tables")
    r.add_argument("--runs", type=int, default=50)
    r.add_argument("--heading-runs", type=int, default=20)
    r.add_argument("--out", type=Path, default=Path("docs"))
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)

    if args.cmd == "download":
        print(download_oxts(args.drive, args.dest))
    elif args.cmd == "prepare":
        save_processed(load_oxts_dir(args.oxts_dir), args.out)
        print(args.out)
    else:
        report(args.runs, args.out, args.heading_runs, args.workers)


if __name__ == "__main__":  # pragma: no cover
    main()
