"""Length-aware rescoring of saved beams (CPU, no torch).

Question: plain beam scores are SUMS of token log-probabilities, so they favour short programs.
Does rescoring the same candidates with a length correction

    score = logp / n_tokens**alpha + beta * n_tokens        (alpha=beta=0: the original score)

recover long programs and reduce "too few steps" errors?

For each beam directory (needs beams_dev.json and beams_test.json) the script
  1. diagnoses what rescoring could possibly fix: for 3+ step questions, how often does ANY
     candidate have the gold number of steps / the right answer, and how long is the top-1;
  2. picks (mode, alpha, beta, temp) on DEV only, over a small grid, separately for
     (a) the original score (alpha=beta=0) and (b) length-aware scores;
  3. evaluates each selection ONCE on TEST: EA/PA, EA by steps, mechanism of the wrong answers,
     paired comparison (fixed/broke, exact McNemar, bootstrap CI) against beam top-1,
     against the best original-score selection, and against the first directory given.

Usage:
  python scripts/14_length_aware_rescoring.py --beams runs/gen_beam --name released
  python scripts/14_length_aware_rescoring.py --beams runs/gen_len/a0 runs/gen_len/a1 --name len_search
Writes results/length_aware_<name>.json and <beams dir>/pred_test_lenaware.json.
"""
import argparse
import itertools
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from finqadiag.data import load_all  # noqa: E402
from finqadiag.dsl import program_to_tokens  # noqa: E402
from finqadiag.mechanisms import mechanism  # noqa: E402
from finqadiag.metrics import answers_match, execution_correct  # noqa: E402
from finqadiag.rerank import evaluate_prepared, prepare, select_adjusted  # noqa: E402
from finqadiag.stats import mcnemar_exact, paired_bootstrap_ci, paired_counts  # noqa: E402
from finqadiag.taxonomy import gold_axes  # noqa: E402

ALPHAS = (0.0, 0.5, 1.0)
BETAS = (0.0, 0.05, 0.1, 0.2, 0.4)
TEMPS = (1.0, 2.0)


def grid(kmax):
    """(mode, temp, alpha, beta, k).  Original-score settings first, so ties on dev keep the simpler score."""
    ks = [k for k in (8, 16, 32) if k <= kmax] or [kmax]
    cfgs = [("top1", 1.0, 0.0, 0.0, kmax)] + [("marginal", t, 0.0, 0.0, k) for t in TEMPS for k in ks]
    for a, b in itertools.product(ALPHAS, BETAS):
        if a == 0.0 and b == 0.0:
            continue
        cfgs.append(("top1", 1.0, a, b, kmax))
        cfgs += [("marginal", t, a, b, k) for t in TEMPS for k in ks]
    return cfgs


def best_of(scores, cfgs):
    best = cfgs[0]
    for c in cfgs:
        if scores[c][0] > scores[best][0]:
            best = c
    return best


def correct_vec(chosen, examples):
    return [bool(execution_correct(chosen[e.id], e.table, e.exe_ans)) for e in examples]


def by_steps(vec, examples):
    out = {}
    for ok, e in zip(vec, examples):
        d = out.setdefault(gold_axes(e)["steps_bin"], [0, 0])
        d[0] += 1
        d[1] += ok
    return {b: {"n": n, "ea": c / n} for b, (n, c) in sorted(out.items())}


def mechanisms(chosen, examples):
    c, c3 = Counter(), Counter()
    for e in examples:
        s = chosen[e.id]
        if not execution_correct(s, e.table, e.exe_ans):
            m = mechanism(s, e.steps)
            c[m] += 1
            if gold_axes(e)["steps_bin"] == "3+":
                c3[m] += 1
    return {"all": dict(c), "3+": dict(c3)}


def compare(vec, ref, label):
    fixed, broke = paired_counts(vec, ref)
    d, lo, hi = paired_bootstrap_ci(vec, ref)
    return {"vs": label, "fixed": fixed, "broke": broke, "mcnemar_p": mcnemar_exact(fixed, broke),
            "ea_diff": d, "ci95": [lo, hi]}


def diagnose(prep, examples):
    """What could rescoring fix?  Per steps bin, on test."""
    rows = {}
    for e in examples:
        p = prep[e.id]
        g = len(e.steps)
        r = rows.setdefault(gold_axes(e)["steps_bin"], Counter())
        r["n"] += 1
        top = p[0][0] if p else None
        r["top_steps"] += len(top) if top else 0
        r["gold_steps"] += g
        r["top_shorter"] += bool(top is not None and len(top) < g)
        ok = [(s, v) for s, v, _, _ in p if s is not None and v is not None]
        r["any_gold_length"] += any(len(s) == g for s, _ in ok)
        r["any_correct"] += any(answers_match(v, e.exe_ans) for _, v in ok)
        r["any_correct_not_top1"] += any(answers_match(v, e.exe_ans) for _, v in ok[1:]) and not \
            bool(execution_correct(top, e.table, e.exe_ans))
    return {b: {"n": r["n"], "mean_top_steps": r["top_steps"] / r["n"], "mean_gold_steps": r["gold_steps"] / r["n"],
                "top1_shorter_than_gold": r["top_shorter"] / r["n"],
                "any_candidate_with_gold_length": r["any_gold_length"] / r["n"],
                "any_candidate_correct": r["any_correct"] / r["n"],
                "correct_candidate_but_top1_wrong": r["any_correct_not_top1"] / r["n"]}
            for b, r in sorted(rows.items())}


def run_dir(d, D, ref_top=None):
    P = {s: json.load(open(os.path.join(d, f"beams_{s}.json"))) for s in ("dev", "test")}
    ex = {s: [e for e in D[s] if e.id in P[s]] for s in ("dev", "test")}       # supports --limit smoke runs
    prep = {s: {e.id: prepare(P[s][e.id]["beams"], e) for e in ex[s]} for s in ex}
    kmax = max(len(v["beams"]) for v in P["dev"].values())
    cfgs = grid(kmax)

    def run(split, c):
        pk = {i: p[:c[4]] for i, p in prep[split].items()}
        return evaluate_prepared(pk, ex[split], c[0], c[1], c[2], c[3])

    dev = {c: run("dev", c)[:2] for c in cfgs}
    orig = [c for c in cfgs if c[2] == 0.0 and c[3] == 0.0 and c[0] == "marginal"]
    chosen_cfg = {"beam top-1": ("top1", 1.0, 0.0, 0.0, kmax),
                  "best original score (dev-selected)": best_of(dev, orig),
                  "best length-aware (dev-selected)": best_of(dev, [c for c in cfgs if c[2] or c[3]])}
    res = {"n_dev": len(ex["dev"]), "n_test": len(ex["test"]), "n_beams": max(len(v["beams"]) for v in P["test"].values()),
           "diagnosis_test": diagnose(prep["test"], ex["test"]),
           "dev_grid": {str(c): v for c, v in dev.items()}, "test": {}}
    vecs = {}
    for name, c in chosen_cfg.items():
        ea, pa, chosen = run("test", c)
        vecs[name] = correct_vec(chosen, ex["test"])
        res["test"][name] = {"config": {"mode": c[0], "temp": c[1], "alpha": c[2], "beta": c[3], "k": c[4]},
                             "dev_ea": dev[c][0], "ea": ea, "pa": pa, "by_steps": by_steps(vecs[name], ex["test"]),
                             "mechanism": mechanisms(chosen, ex["test"])}
        if name.startswith("best length"):
            json.dump({e.id: {"tokens": program_to_tokens(chosen[e.id]) if chosen[e.id] else [],
                              "facts": P["test"][e.id].get("facts", [])} for e in ex["test"]},
                      open(os.path.join(d, "pred_test_lenaware.json"), "w"))
    la = res["test"]["best length-aware (dev-selected)"]
    la["paired"] = [compare(vecs["best length-aware (dev-selected)"], vecs["beam top-1"], "beam top-1"),
                    compare(vecs["best length-aware (dev-selected)"],
                            vecs["best original score (dev-selected)"], "best original score")]
    if ref_top is not None and len(ref_top) == len(vecs["beam top-1"]):
        la["paired"].append(compare(vecs["best length-aware (dev-selected)"], ref_top, "reference decode, beam top-1"))
    return res, vecs["beam top-1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--beams", nargs="+", required=True, help="beam directories; the first is the reference")
    ap.add_argument("--name", default="released")
    a = ap.parse_args()
    D = load_all(a.data)
    out, ref_top = {}, None
    for d in a.beams:
        res, top_vec = run_dir(d, D, ref_top)
        if ref_top is None:
            ref_top = top_vec
        out[d] = res
        print(f"\n=== {d}  ({res['n_beams']} beams, test n={res['n_test']})")
        for b, v in res["diagnosis_test"].items():
            print(f"  steps {b}: n={v['n']:4d} top-1 length {v['mean_top_steps']:.2f} vs gold {v['mean_gold_steps']:.2f}; "
                  f"top-1 shorter than gold {v['top1_shorter_than_gold']:.2f}; "
                  f"some candidate has gold length {v['any_candidate_with_gold_length']:.2f}; "
                  f"some candidate correct {v['any_candidate_correct']:.2f}")
        for name, t in res["test"].items():
            c = t["config"]
            print(f"  TEST {name:38s} {c['mode']:8s} k={c['k']} T={c['temp']} alpha={c['alpha']} beta={c['beta']}: "
                  f"EA {t['ea']:.4f} PA {t['pa']:.4f}  by steps "
                  + " ".join(f"{b}:{v['ea']:.2f}" for b, v in t["by_steps"].items())
                  + f"  too_few(3+) {t['mechanism']['3+'].get('too_few_steps', 0)}")
        for p in res["test"]["best length-aware (dev-selected)"]["paired"]:
            print(f"    length-aware vs {p['vs']}: fixed {p['fixed']} broke {p['broke']} McNemar p={p['mcnemar_p']:.3f} "
                  f"dEA {100 * p['ea_diff']:+.2f} CI [{100 * p['ci95'][0]:+.2f}, {100 * p['ci95'][1]:+.2f}]")
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/length_aware_{a.name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
