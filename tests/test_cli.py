import numpy as np

from statefusion.cli import _table, main
from tests.test_data import _write_oxts


def test_prepare_command(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    root = _write_oxts(tmp_path / "oxts", ["2011-09-30 13:00:00.000", "2011-09-30 13:00:00.010"])
    out = tmp_path / "d.csv.gz"
    main(["prepare", str(root), str(out)])
    assert out.exists() and str(out) in capsys.readouterr().out


def test_table_formatting() -> None:
    md = _table([{"a": "x", "b": float(np.pi)}])
    assert md.splitlines()[2] == "| x | 3.14 |"
