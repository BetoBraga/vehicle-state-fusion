from pathlib import Path

import numpy as np
import pytest

from statefusion.data import (
    OXTS_FIELDS,
    geodetic_to_enu,
    ground_truth_from_oxts,
    load_oxts_dir,
    load_processed,
    save_processed,
)


def test_enu_origin_and_small_offsets() -> None:
    o = (48.97, 8.47, 200.0)
    enu = geodetic_to_enu(
        np.array([48.97, 48.97 + 1e-4, 48.97]),
        np.array([8.47, 8.47, 8.4701]),
        np.array([200.0, 200.0, 210.0]),
        o,
    )
    np.testing.assert_allclose(enu[0], 0, atol=1e-6)
    assert enu[1, 1] == pytest.approx(11.12, abs=0.02)  # 1e-4 deg latitude ~ 11.1 m north
    assert enu[2, 0] == pytest.approx(7.31, abs=0.02)  # 1e-4 deg longitude at 49 N ~ 7.3 m east
    assert enu[2, 2] == pytest.approx(10.0, abs=0.01)


def _write_oxts(root: Path, stamps: list[str]) -> Path:
    (root / "data").mkdir(parents=True)
    (root / "timestamps.txt").write_text("\n".join(stamps) + "\n")
    for i, _ in enumerate(stamps):
        row = np.zeros(len(OXTS_FIELDS))
        row[:3] = [49.0, 8.4, 100.0]
        row[5] = 0.1 * i  # yaw
        row[7] = 5.0  # ve
        (root / "data" / f"{i:010d}.txt").write_text(" ".join(f"{v:.6f}" for v in row))
    return root


def test_loader_drops_out_of_order_samples(tmp_path: Path) -> None:
    stamps = [
        "2011-09-30 13:00:00.000",
        "2011-09-30 13:00:00.010",
        "2011-09-30 13:00:00.005",  # out of order
        "2011-09-30 13:00:00.020",
    ]
    df = load_oxts_dir(_write_oxts(tmp_path / "oxts", stamps))
    assert len(df) == 3
    np.testing.assert_allclose(df["t"], [0.0, 0.01, 0.02])
    out = tmp_path / "x.csv.gz"
    save_processed(df, out)
    again = load_processed(out)
    np.testing.assert_allclose(again["yaw"], df["yaw"])
    gt = ground_truth_from_oxts(again)
    # velocity of 5 m/s east, rotated into the heading frame
    np.testing.assert_allclose(gt.vx, 5 * np.cos(gt.yaw), atol=1e-6)
    np.testing.assert_allclose(gt.vy, -5 * np.sin(gt.yaw), atol=1e-6)


def test_loader_checks_file_count(tmp_path: Path) -> None:
    root = _write_oxts(tmp_path / "oxts", ["2011-09-30 13:00:00.000"])
    (root / "timestamps.txt").write_text("2011-09-30 13:00:00.000\n2011-09-30 13:00:00.010\n")
    with pytest.raises(ValueError, match="timestamps"):
        load_oxts_dir(root)


def test_shipped_kitti_drive_is_sane(kitti) -> None:  # type: ignore[no-untyped-def]
    dt = np.diff(kitti.t)
    assert dt.min() > 0 and np.median(dt) == pytest.approx(0.01, abs=1e-4)
    assert 0 < kitti.vx.max() < 20
    assert np.abs(kitti.sideslip[kitti.vx > 3]).max() < np.radians(10)
    assert kitti.px[0] == pytest.approx(0.0, abs=1e-6)
