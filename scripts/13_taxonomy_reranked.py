"""Option 1: re-run the error taxonomy on the reranked predictions (CPU, no torch).

Compares beam top-1 with the voting and learned rerankers on: failure locus, error type
(non-executable / structure / operand), error mechanism, and EA by steps / modality.
Needs: runs/gen_beam/{beams_test,pred_test,pred_test_voting,pred_test_learned,pred_test_oracle}.json
       (the last two files are written by scripts 10 and 11).
Writes results/taxonomy_reranked.json
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from finqadiag.data import load_all  # noqa: E402
from finqadiag.dsl import ProgramError, parse_tokens  # noqa: E402
from finqadiag.mechanisms import mechanism  # noqa: E402
from finqadiag.metrics import execution_correct  # noqa: E402
from finqadiag.taxonomy import breakdown, locus_totals, tags_from_predictions  # noqa: E402

R = "runs/gen_beam"


def main():
    ex = load_all("data/raw")["test"]
    beams = json.load(open(f"{R}/beams_test.json"))
    base = json.load(open(f"{R}/pred_test.json"))
    runs = {"beam top-1": {e.id: {"tokens": beams[e.id]["beams"][0]["tokens"] if beams[e.id]["beams"] else [],
                                  "facts": base[e.id]["facts"]} for e in ex},
            "voting": json.load(open(f"{R}/pred_test_voting.json")),
            "learned": json.load(open(f"{R}/pred_test_learned.json"))}
    oracle = json.load(open(f"{R}/pred_test_oracle.json"))
    out = {}
    for name, pred in runs.items():
        tags = tags_from_predictions(ex, pred, oracle)
        mech = Counter()
        for e in ex:
            try:
                s = parse_tokens(pred[e.id]["tokens"])
            except ProgramError:
                s = None
            if not execution_correct(s, e.table, e.exe_ans):
                mech[mechanism(s, e.steps)] += 1
        n = len(tags)
        out[name] = {"ea": sum(bool(t["correct_ea"]) for t in tags) / n,
                     "pa": sum(bool(t["correct_pa"]) for t in tags) / n,
                     "locus": locus_totals(tags),
                     "error_type": dict(Counter(str(t["error_type"]) for t in tags)),
                     "mechanism": dict(mech),
                     "steps_bin": {c: v["ea"] for c, v in breakdown(tags, "steps_bin").items()},
                     "modality": {c: v["ea"] for c, v in breakdown(tags, "modality").items()}}
        print(name, f"EA {out[name]['ea']:.4f} PA {out[name]['pa']:.4f}")
        for k in ("locus", "error_type", "mechanism", "steps_bin", "modality"):
            print("  ", k, out[name][k])
    json.dump(out, open("results/taxonomy_reranked.json", "w"), indent=1)


if __name__ == "__main__":
    main()
