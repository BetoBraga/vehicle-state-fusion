from pathlib import Path

import pytest

from statefusion.data import GroundTruth, ground_truth_from_oxts, load_processed
from statefusion.synthetic import racetrack

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="session")
def track() -> GroundTruth:
    return racetrack(duration_s=40.0)


@pytest.fixture(scope="session")
def kitti() -> GroundTruth:
    """First 40 s of the shipped KITTI drive 0033 ground truth."""
    return ground_truth_from_oxts(load_processed(DATA / "2011_09_30_drive_0033_oxts.csv.gz")).slice(
        0.0, 40.0
    )
