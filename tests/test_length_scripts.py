"""Plumbing tests for scripts 14 and 15 on the real dev/test files with SYNTHETIC beams
(the gold program, plus a shorter wrong program with a better sum log-prob).  Numbers are fixtures."""
import importlib.util
import json
import os

import pytest

from finqadiag import dsl
from finqadiag.data import load_split

ROOT = os.path.join(os.path.dirname(__file__), "..")
DEV = os.path.join(ROOT, "data", "raw", "dev.json")
pytestmark = pytest.mark.skipif(not os.path.exists(DEV), reason="FinQA data not downloaded")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_grid_starts_with_unmodified_score_and_has_k():
    m = _load("14_length_aware_rescoring")
    g = m.grid(16)
    assert g[0] == ("top1", 1.0, 0.0, 0.0, 16)
    assert all(c[2] == 0.0 and c[3] == 0.0 for c in g[:3])
    assert {c[4] for c in g} == {8, 16}
    assert m.grid(4)[0][4] == 4


def test_script14_run_dir_on_synthetic_beams(tmp_path):
    m = _load("14_length_aware_rescoring")
    D = {s: load_split(os.path.join(ROOT, "data", "raw", f"{s}.json"))[:40] for s in ("dev", "test")}
    for s, exs in D.items():
        beams = {}
        for e in exs:
            gold = dsl.program_to_tokens(e.steps)
            short = dsl.program_to_tokens(e.steps[:1]) if len(e.steps) > 1 else ["add", "(", "1", ",", "1", ")", "EOF"]
            beams[e.id] = {"beams": [{"tokens": short, "logp": -1.0}, {"tokens": gold, "logp": -1.5}],
                           "facts": []}
        json.dump(beams, open(tmp_path / f"beams_{s}.json", "w"))
    res, top_vec = m.run_dir(str(tmp_path), D)
    t = res["test"]
    assert set(t) == {"beam top-1", "best original score (dev-selected)", "best length-aware (dev-selected)"}
    assert len(top_vec) == 40 and res["n_beams"] == 2
    # the wrong short program wins on summed log-prob; a length correction must be able to undo that
    assert t["best length-aware (dev-selected)"]["ea"] >= t["beam top-1"]["ea"]
    assert t["best length-aware (dev-selected)"]["dev_ea"] >= res["dev_grid"][str(("top1", 1.0, 0.0, 0.0, 2))][0]
    assert (tmp_path / "pred_test_lenaware.json").exists()
    assert set(res["diagnosis_test"]) <= {"1", "2", "3+"}
