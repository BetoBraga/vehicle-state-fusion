"""Loading KITTI raw OXTS (GPS/INS) logs and turning them into a planar ground truth.

The KITTI raw recordings carry an OXTS RT3003 unit: a dual-antenna RTK GNSS receiver tightly
coupled with a tactical-grade IMU, logged at 100 Hz in the ``*_extract`` archives. Its fused
solution (centimetre-level position, ~0.1 deg heading) is what we use as *ground truth*. The
sensor streams that our filters consume are derived from its body-frame rate/acceleration
channels and corrupted with a consumer-grade error model (see :mod:`statefusion.sensors`).
"""

from __future__ import annotations

import gzip
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

OXTS_FIELDS: tuple[str, ...] = (
    "lat",
    "lon",
    "alt",
    "roll",
    "pitch",
    "yaw",
    "vn",
    "ve",
    "vf",
    "vl",
    "vu",
    "ax",
    "ay",
    "az",
    "af",
    "al",
    "au",
    "wx",
    "wy",
    "wz",
    "wf",
    "wl",
    "wu",
    "pos_accuracy",
    "vel_accuracy",
    "navstat",
    "numsats",
    "posmode",
    "velmode",
    "orimode",
)

KITTI_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/{drive}/{drive}_extract.zip"

# WGS84 ellipsoid
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)


def geodetic_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, alt: np.ndarray) -> np.ndarray:
    """WGS84 geodetic coordinates to Earth-centred Earth-fixed metres, shape (N, 3)."""
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    n = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
    x = (n + alt) * np.cos(lat) * np.cos(lon)
    y = (n + alt) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - _E2) + alt) * np.sin(lat)
    return np.column_stack([x, y, z])


def geodetic_to_enu(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt: np.ndarray,
    origin: tuple[float, float, float],
) -> np.ndarray:
    """Exact geodetic -> local East-North-Up tangent plane around ``origin`` (lat, lon, alt)."""
    lat0, lon0, alt0 = origin
    d = geodetic_to_ecef(np.atleast_1d(lat_deg), np.atleast_1d(lon_deg), np.atleast_1d(alt))
    d = d - geodetic_to_ecef(np.array([lat0]), np.array([lon0]), np.array([alt0]))
    la, lo = np.radians(lat0), np.radians(lon0)
    rot = np.array(
        [
            [-np.sin(lo), np.cos(lo), 0.0],
            [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
            [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)],
        ]
    )
    return d @ rot.T


def load_oxts_dir(oxts_dir: str | Path) -> pd.DataFrame:
    """Read a KITTI ``oxts/`` folder (``timestamps.txt`` + ``data/*.txt``) into a DataFrame.

    Samples with a timestamp that does not strictly increase are dropped: the raw extract logs
    contain a handful of out-of-order packets that would otherwise produce ``dt <= 0``.
    """
    oxts_dir = Path(oxts_dir)
    stamps = [s for s in (oxts_dir / "timestamps.txt").read_text().splitlines() if s.strip()]
    files = sorted((oxts_dir / "data").glob("*.txt"))
    if len(files) != len(stamps):
        raise ValueError(f"{len(files)} data files but {len(stamps)} timestamps in {oxts_dir}")
    rows = [np.array(f.read_text().split(), dtype=float) for f in files]
    df = pd.DataFrame(np.vstack(rows), columns=list(OXTS_FIELDS))
    df.insert(0, "stamp", pd.to_datetime(stamps))
    return _drop_non_monotonic(df)


def _drop_non_monotonic(df: pd.DataFrame) -> pd.DataFrame:
    t = df["stamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    keep = np.zeros(len(t), dtype=bool)
    last = float("-inf")
    for i, ti in enumerate(t):
        if ti > last + 1e5:  # at least 0.1 ms after the last kept sample
            keep[i] = True
            last = float(ti)
    out = df.loc[keep].reset_index(drop=True)
    out.insert(1, "t", (t[keep] - t[keep][0]) / 1e9)
    return out


@dataclass(frozen=True)
class GroundTruth:
    """Planar reference trajectory in a local ENU frame (x = East, y = North).

    ``yaw`` follows the KITTI convention: 0 = East, positive counter-clockwise, which is exactly
    the ENU heading, so no remapping is needed. Body-frame velocities ``vx`` (forward) and ``vy``
    (left) are the navigation velocity (``ve``, ``vn``) rotated into the heading frame. The OXTS
    ``vf``/``vl`` channels are *not* used: on KITTI ``vl`` disagrees with the rotated navigation
    velocity by ~0.25 m/s and is three times less consistent with the lateral accelerometer and
    with the integrated position (see ``scripts/check_kinematics.py``).
    """

    t: np.ndarray
    px: np.ndarray
    py: np.ndarray
    yaw: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    wz: np.ndarray  # yaw rate about the local vertical (rad/s)
    ax: np.ndarray  # forward specific force, earth-parallel (m/s^2)
    ay: np.ndarray  # leftward specific force, earth-parallel (m/s^2)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def sideslip(self) -> np.ndarray:
        """Vehicle sideslip angle beta = atan2(vy, vx) (rad); undefined near standstill."""
        return np.arctan2(self.vy, np.maximum(self.vx, 0.5))

    def slice(self, start: float, stop: float) -> GroundTruth:
        m = (self.t >= start) & (self.t < stop)
        return GroundTruth(*(getattr(self, f)[m] for f in self.__dataclass_fields__))


def ground_truth_from_oxts(df: pd.DataFrame) -> GroundTruth:
    first = df.iloc[0]
    enu = geodetic_to_enu(
        df["lat"].to_numpy(),
        df["lon"].to_numpy(),
        df["alt"].to_numpy(),
        (float(first["lat"]), float(first["lon"]), float(first["alt"])),
    )
    yaw = df["yaw"].to_numpy()
    ve, vn = df["ve"].to_numpy(), df["vn"].to_numpy()
    c, s = np.cos(yaw), np.sin(yaw)
    return GroundTruth(
        t=df["t"].to_numpy(),
        px=enu[:, 0],
        py=enu[:, 1],
        yaw=yaw,
        vx=c * ve + s * vn,
        vy=-s * ve + c * vn,
        wz=df["wu"].to_numpy(),
        ax=df["af"].to_numpy(),
        ay=df["al"].to_numpy(),
    )


def save_processed(df: pd.DataFrame, path: str | Path) -> None:
    """Store a loaded OXTS frame as a compact gzip CSV (what ships in ``data/``)."""
    cols = ["stamp", *OXTS_FIELDS]
    with gzip.open(path, "wt") as fh:
        df[cols].to_csv(fh, index=False, float_format="%.10g")


def load_processed(path: str | Path) -> pd.DataFrame:
    with gzip.open(path, "rt") as fh:
        df = pd.read_csv(io.StringIO(fh.read()), parse_dates=["stamp"])
    return _drop_non_monotonic(df)


def download_oxts(drive: str, dest: str | Path, workers: int = 12) -> Path:
    """Fetch only the OXTS files of a KITTI raw ``*_extract.zip`` using HTTP range requests.

    The archives are 6-30 GB because they also hold camera and lidar data; ``remotezip`` lets us
    pull the ~2 MB of OXTS text without downloading the rest. Requires the ``download`` extra.
    """
    import concurrent.futures as cf
    import time

    from remotezip import RemoteZip

    url = KITTI_URL.format(drive=drive)
    dest = Path(dest)
    with RemoteZip(url) as z:
        infos = [i for i in z.infolist() if "/oxts/" in i.filename and not i.is_dir()]

    def fetch(chunk: list) -> None:
        with RemoteZip(url) as z:
            for info in chunk:
                target = dest / info.filename
                if target.exists() and target.stat().st_size > 0:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                for attempt in range(6):
                    try:
                        payload = z.read(info)
                    except Exception:
                        time.sleep(2 * (attempt + 1))
                        continue
                    target.write_bytes(payload)
                    break
                else:
                    raise RuntimeError(f"could not fetch {info.filename}")

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(fetch, [infos[i::workers] for i in range(workers)]))
    date = drive[:10]
    return dest / date / f"{drive}_extract" / "oxts"
