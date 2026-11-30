"""Check how well the OXTS channels obey the planar kinematic model used by the filters.

Prints, for two candidate definitions of the body-frame velocity, the residual between the
numerically differentiated velocity and the IMU-predicted derivative. Used to justify the
ground-truth definition in ``statefusion.data.ground_truth_from_oxts``.

    python scripts/check_kinematics.py data/2011_09_30_drive_0033_oxts.csv.gz
"""

import sys

import numpy as np
from scipy.ndimage import uniform_filter1d

from statefusion.data import load_processed


def main(path: str) -> None:
    df = load_processed(path)
    t = df["t"].to_numpy()
    dt = np.diff(t)
    yaw, wz = df["yaw"].to_numpy(), df["wu"].to_numpy()
    ax, ay = df["af"].to_numpy(), df["al"].to_numpy()
    c, s = np.cos(yaw), np.sin(yaw)
    ve, vn = df["ve"].to_numpy(), df["vn"].to_numpy()
    candidates = {
        "rotated nav velocity": (c * ve + s * vn, -s * ve + c * vn),
        "OXTS vf / vl": (df["vf"].to_numpy(), df["vl"].to_numpy()),
    }

    def mid(a: np.ndarray) -> np.ndarray:
        return 0.5 * (a[1:] + a[:-1])

    for name, (vx, vy) in candidates.items():
        lat = np.diff(vy) / dt - mid(ay - wz * vx)
        lon = np.diff(vx) / dt - mid(ax + wz * vy)
        print(
            f"{name:22s} lateral residual (0.5 s avg) std {np.std(uniform_filter1d(lat, 50)):.3f}"
            f"  longitudinal {np.std(uniform_filter1d(lon, 50)):.3f} m/s^2"
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/2011_09_30_drive_0033_oxts.csv.gz")
