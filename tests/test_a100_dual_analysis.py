import csv
import math
from pathlib import Path

import numpy as np
import pytest

from benchmarks.a100_weekly import analyze_paired, analyze_scaling
from experiments.heat_a100.verify_heat import boundary_error, l2_error, read_cells

REPO = Path(__file__).resolve().parents[1]


def test_paired_capture_renumbers_rounds_and_retains_residual_clock(tmp_path):
    archive = REPO / "evidence" / "a100-multirhs-20261206"
    raw = tmp_path / "raw"
    raw.mkdir()
    inputs = {}
    for cohort, filename in (("sine", "q8_multirhs.csv"), ("localized", "localized_q8.csv")):
        with (archive / filename).open(newline="", encoding="utf-8-sig") as handle:
            inputs[cohort] = [row for row in csv.DictReader(handle) if row["round"] == "1"]
    for pair, first in enumerate(analyze_paired.ORDER, 1):
        second = "localized" if first == "sine" else "sine"
        for order, cohort in enumerate((first, second), 1):
            lines = ["preparation,1,2,3"]
            lines.extend("multirhs," + ",".join(row[k] for k in analyze_paired.FIELDS) for row in inputs[cohort])
            (raw / f"{pair:02d}-{order}-{cohort}.log").write_text("\n".join(lines), encoding="utf-8")
    preparation = analyze_paired.capture_tables(tmp_path)
    assert [row["load"] for row in preparation[::2]] == list(analyze_paired.ORDER)
    groups = {cohort: analyze_paired.group_csv(tmp_path / f"{cohort}_paired.csv") for cohort in inputs}
    crossings = analyze_paired.crossings(groups)
    for cohort in inputs:
        rows = [row for row in crossings if row["load"] == cohort]
        assert len(rows) == 6
        for kind in analyze_paired.COSTS:
            timings = {(row["method"], int(row["rhs"])): float(row[kind]) for row in inputs[cohort]}
            expected = next((k for k in range(1, 13) if timings["lor-amg", k] < timings["p-mg", k]), None)
            assert [row[kind] for row in rows] == [expected] * 6


def test_pmon_preserves_nonbenchmark_gpu_processes_and_unavailable_values(tmp_path):
    path = tmp_path / "pmon.log"
    path.write_text(
        "#Date Time gpu pid type sm mem enc dec jpg ofa fb ccpm command\n"
        "#YYYYMMDD HH:MM:SS Idx # C/G % % % % % % MB MB name\n"
        "20261209 10:00:00 0 44 C 15 8 - - - - 320 0 mfem_weekly\n"
        "20261209 10:00:01 0 99 C - - - - - - 0 0 peer\n"
        "20261209 10:00:02 0 - - - - - - - - - - -\n",
        encoding="utf-8",
    )
    assert analyze_scaling.read_pmon(path) == [
        {"gpu": 0, "pid": 44, "sm": 15, "fb": 320}, {"gpu": 0, "pid": 99, "sm": None, "fb": 0},
    ]


def test_independent_heat_integrates_and_checks_shuffled_cells(tmp_path):
    path = tmp_path / "field.csv"
    # u_h = xy/20 is the exact boundary lift at T=1/2.
    cells = [[x, y, x+0.5, y+0.5, *(a*b/20 for b in (y, y+0.5) for a in (x, x+0.5))]
             for x, y in [(0.5, 0.5), (0, 0), (0, 0.5), (0.5, 0)]]
    np.savetxt(path, cells, delimiter=",")
    nodes = read_cells(path, 2, 1)
    assert boundary_error(nodes, 2, 1) <= 1e-16
    assert l2_error(nodes, 2, 1) == pytest.approx(math.exp(-0.5)/2, rel=1e-12)
    assert l2_error(nodes, 2, 1, reference=nodes*0) == pytest.approx(1/60, rel=1e-12)
    cells[0][4] = 1.0
    np.savetxt(path, cells, delimiter=",")
    with pytest.raises(ValueError, match="Discontinuous"):
        read_cells(path, 2, 1)
