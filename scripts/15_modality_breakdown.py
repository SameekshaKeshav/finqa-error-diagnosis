"""Table vs text vs hybrid: how do accuracy and failure mechanism depend on the evidence type? (CPU)

Evidence type of a question = where its gold supporting facts are (table / text / hybrid), from the
gold annotation (taxonomy.modality).  Uses the four independently trained greedy runs
(runs/gen_released, _s1, _s2, gen_beam) so that the numbers are not one lucky seed.

Writes results/modality_breakdown.json and report/table_modality.tex.
Descriptive only: the explanations offered in the report (row/column structure, distractor numbers
in text, training imbalance) are interpretations, not tested here.
"""
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from finqadiag.data import load_all  # noqa: E402
from finqadiag.dsl import ProgramError, parse_tokens  # noqa: E402
from finqadiag.mechanisms import mechanism  # noqa: E402
from finqadiag.metrics import execution_correct  # noqa: E402
from finqadiag.taxonomy import gold_axes  # noqa: E402

RUNS = ["gen_released", "gen_released_s1", "gen_released_s2", "gen_beam"]
MODS = ("table", "text", "hybrid")
BINS = ("1", "2", "3+")
MECH = ("wrong_operand", "too_few_steps", "too_many_steps", "wrong_operator")
pct = lambda x: f"{100 * x:.0f}"  # noqa: E731


def steps_of(pred, e):
    try:
        return parse_tokens(pred[e.id]["tokens"])
    except ProgramError:
        return None


def main():
    D = load_all("data/raw")
    test, train = D["test"], D["train"]
    P = {r: json.load(open(f"runs/{r}/pred_test.json")) for r in RUNS}
    ax = {e.id: gold_axes(e) for e in test}

    counts = Counter((ax[e.id]["modality"], ax[e.id]["steps_bin"]) for e in test)
    # EA per (modality, steps bin), averaged over the runs
    ea = {m: {b: [] for b in BINS + ("all",)} for m in MODS}
    mech = {m: Counter() for m in MODS}
    n_wrong = Counter()
    for r in RUNS:
        hit = defaultdict(lambda: [0, 0])
        for e in test:
            s = steps_of(P[r], e)
            ok = bool(execution_correct(s, e.table, e.exe_ans))
            m, b = ax[e.id]["modality"], ax[e.id]["steps_bin"]
            for key in ((m, b), (m, "all")):
                hit[key][0] += 1
                hit[key][1] += ok
            if not ok:
                mech[m][mechanism(s, e.steps)] += 1
                n_wrong[m] += 1
        for (m, b), (n, c) in hit.items():
            ea[m][b].append(c / n)
    out = {"runs": RUNS, "n_test": {m: {b: counts[(m, b)] for b in BINS} for m in MODS},
           "ea_mean": {m: {b: st.mean(v) for b, v in d.items() if v} for m, d in ea.items()},
           "ea_sd": {m: {b: st.stdev(v) for b, v in d.items() if len(v) > 1} for m, d in ea.items()},
           "n_wrong_pooled": dict(n_wrong),
           "mechanism_share": {m: {k: mech[m][k] / max(n_wrong[m], 1) for k in MECH + ("other",)} for m in MODS},
           "train_share": {m: sum(gold_axes(e)["modality"] == m for e in train) / len(train) for m in MODS},
           "mean_gold_facts_test": {m: st.mean([len(e.gold_ids) for e in test if ax[e.id]["modality"] == m]) for m in MODS}}
    for m in MODS:
        out["mechanism_share"][m]["other"] = 1 - sum(out["mechanism_share"][m][k] for k in MECH)
    # retrieval completeness of the released retriever (taxonomy of script 07), if present
    path = "results/taxonomy_released.csv"
    if os.path.exists(path):
        import csv
        rows = list(csv.DictReader(open(path)))
        out["retrieval_complete"] = {m: sum(r["retrieval"] == "complete" for r in rows if r["modality"] == m)
                                     / max(1, sum(r["modality"] == m for r in rows)) for m in MODS}
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/modality_breakdown.json", "w"), indent=1)

    print("EA (%, mean of 4 runs) by evidence type x program length (n in test)")
    for m in MODS:
        print(f"  {m:6s} " + "  ".join(f"{b}: {pct(out['ea_mean'][m][b])} (n={counts[(m, b)]})" for b in BINS)
              + f"  all: {pct(out['ea_mean'][m]['all'])}  train share {pct(out['train_share'][m])}%  "
              f"gold facts {out['mean_gold_facts_test'][m]:.2f}")
    print("mechanism share of wrong answers (pooled over runs)")
    for m in MODS:
        print(f"  {m:6s} " + "  ".join(f"{k}: {pct(v)}" for k, v in out["mechanism_share"][m].items())
              + f"   (n wrong = {n_wrong[m]})")
    rows = []
    for m in MODS:
        e = out["ea_mean"][m]
        rows.append(f"{m} & {pct(out['train_share'][m])} & {pct(e['1'])} & {pct(e['2'])} & {pct(e['3+'])} & {pct(e['all'])} & "
                    + " & ".join(pct(out["mechanism_share"][m][k]) for k in MECH) + r" \\")
    open("report/table_modality.tex", "w").write(
        "\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n"
        " & Train & \\multicolumn{4}{c}{EA (\\%) by steps} & \\multicolumn{4}{c}{Share of wrong answers (\\%)} \\\\\n"
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n"
        "Evidence & \\% & 1 & 2 & 3+ & all & operand & too few & too many & operator \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
