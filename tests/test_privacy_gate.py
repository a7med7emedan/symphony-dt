"""The privacy gate itself: each rule fires on a synthetic offender and the repository passes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_privacy_gate_blocks_and_passes(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import privacy_gate

    (tmp_path / "tests" / "data").mkdir(parents=True)
    (tmp_path / "ok.py").write_text("x = 1\n")
    (tmp_path / "leak.csv").write_text("a,b\n1,2\n")
    (tmp_path / "tests" / "data" / "fixture.csv").write_text("a,b\n1,2\n")
    (tmp_path / "ids.txt").write_text("PATNO,score\n")
    (tmp_path / "big.json").write_text("[" + "0," * 600_000 + "0]")
    (tmp_path / "paths.md").write_text("see /mnt/std-pool/x\n")
    (tmp_path / "nb.ipynb").write_text(json.dumps({"cells": [{"outputs": [{"text": "patno 1"}]}]}))
    found = privacy_gate.check(
        ["ok.py", "leak.csv", "tests/data/fixture.csv", "ids.txt", "big.json", "paths.md", "nb.ipynb"],
        tmp_path,
    )
    codes = sorted(f.split()[0] for f in found)
    assert codes == ["P1", "P2", "P3", "P3", "P4", "P5"]
    assert privacy_gate.main([]) == 0


def test_code_of_record_is_exempt_from_p3_and_p4_only(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import privacy_gate

    record = tmp_path / "analysis" / "scoring_code_of_record" / "job"
    record.mkdir(parents=True)
    (record / "score.py").write_text("ROOT = '/mnt/std-pool/x'\ncols = ['patno']\n")
    names = ["out.csv", "out.json", "draws.npz", "fit.pkl", "t.parquet"]
    for name in names:
        (record / name).write_text("x\n")
    (tmp_path / "analysis" / "elsewhere.py").write_text("ROOT = '/mnt/std-pool/x'  # patno\n")
    rel = [f"analysis/scoring_code_of_record/job/{n}" for n in ["score.py", *names]] + ["analysis/elsewhere.py"]
    codes = sorted(f.split()[0] for f in privacy_gate.check(rel, tmp_path))
    # The script passes. Each data file fails P6, and P1 where it applies. Outside the folder P3 and P4 hold.
    assert codes.count("P6") == 5 and codes.count("P3") == 1 and codes.count("P4") == 1
    assert codes.count("P1") == 4
