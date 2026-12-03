import csv
import sys

import pytest

from src.train import dmd_finetune


def test_mistyped_holdout_driver_is_rejected(tmp_path, monkeypatch):
    with (tmp_path / "manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "driver", "session", "t", "label"])
        writer.writerow(["gA-1/s1_000000.jpg", "gA/1", "s1", "0.0", "0"])
    monkeypatch.setattr(
        sys, "argv",
        ["x", "--frames", str(tmp_path), "--init", str(tmp_path), "--holdout", "gA-1", "--out", str(tmp_path / "o")],
    )
    with pytest.raises(SystemExit, match="matches no driver"):
        dmd_finetune.main()
