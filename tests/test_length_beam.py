"""Length-aware beam search on a tiny random CPU model (plumbing and invariants, not accuracy)."""
import json
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from finqadiag.data import load_split  # noqa: E402
from finqadiag.generator import EOF_IDX, ProgramGenerator, build_items, predict_beam  # noqa: E402
from finqadiag.selectors import released_ranked, topk_selector  # noqa: E402
from finqadiag.tiny import build_tiny_encoder, build_tiny_tokenizer  # noqa: E402

DEV = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "dev.json")
pytestmark = pytest.mark.skipif(not os.path.exists(DEV), reason="FinQA data not downloaded")


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    ex = load_split(DEV)[:8]
    tok = build_tiny_tokenizer(ex)
    model = ProgramGenerator(build_tiny_encoder(len(tok)), dim=32)
    model.out_res.bias.data[EOF_IDX] += 2.5          # random model would otherwise rarely stop
    items = build_items(tok, ex, topk_selector(released_ranked(ex), 5), 512, with_targets=False)
    return model, tok, items


def run(setup, **kw):
    model, tok, items = setup
    return predict_beam(model, tok, items, torch.device("cpu"), beam=4, batch_size=4, max_len=30, **kw)


def test_default_is_sorted_by_logp_and_ends_with_eof(setup):
    out = run(setup)
    for v in out.values():
        lps = [b["logp"] for b in v["beams"]]
        assert lps == sorted(lps, reverse=True) and 0 < len(lps) <= 4
        assert all(b["tokens"][-1] == "EOF" for b in v["beams"])


def test_default_equals_alpha_zero_and_pool_equal_to_beam(setup):
    assert json.dumps(run(setup)) == json.dumps(run(setup, length_alpha=0.0, pool=4))


def test_length_aware_pool_keeps_longer_hypotheses_and_stays_sorted(setup):
    base, la = run(setup), run(setup, length_alpha=1.0, pool=8)
    for k in base:
        lb, ll = base[k]["beams"], la[k]["beams"]
        assert len(ll) >= len(lb)
        assert max(len(b["tokens"]) for b in ll) >= max(len(b["tokens"]) for b in lb)
        lps = [b["logp"] for b in ll]
        assert lps == sorted(lps, reverse=True)
        # the best plain-score hypothesis is never lost
        assert ll[0]["logp"] >= lb[0]["logp"] - 1e-6
