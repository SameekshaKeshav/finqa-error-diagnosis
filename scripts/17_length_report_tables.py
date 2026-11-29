"""LaTeX table and number macros for the length-aware experiments (CPU).

Reads results/length_aware_released.json (script 14 on the original saved beams) and
results/length_aware_len_search.json (script 14 on the retrained model's four decoding variants).
Writes report/table_length.tex and report/numbers_length.tex.
"""
import json

f1 = lambda x: f"{100 * x:.1f}"  # noqa: E731
orig = json.load(open("results/length_aware_released.json"))["runs/gen_beam"]
new = json.load(open("results/length_aware_len_search.json"))
T = {"top": "beam top-1", "vote": "best original score (dev-selected)", "la": "best length-aware (dev-selected)"}
names = {"runs/gen_new/len_a0.0_p16": "ordinary beam (control)", "runs/gen_new/len_a0.5_p16": r"$\alpha{=}0.5$, pool 16",
         "runs/gen_new/len_a1.0_p16": r"$\alpha{=}1$, pool 16", "runs/gen_new/len_a1.0_p32": r"$\alpha{=}1$, pool 32"}


def row(label, r):
    d = r["diagnosis_test"]["3+"]
    t = r["test"]
    return (f"{label} & {d['mean_top_steps']:.2f} & {f1(d['any_candidate_with_gold_length'])} & "
            f"{f1(d['any_candidate_correct'])} & {f1(t[T['top']]['ea'])} & {f1(t[T['vote']]['ea'])} & "
            f"{f1(t[T['la']]['ea'])} \\\\")


rows = [row("first model, ordinary beam", orig)] + [r"\midrule"] + [row(names[k], v) for k, v in new.items()]
open("report/table_length.tex", "w").write(
    "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
    " & \\multicolumn{3}{c}{3+ step questions} & \\multicolumn{3}{c}{Test EA (\\%), all questions} \\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
    "Decoding & top-1 steps & gold-length cand.\\ \\% & correct cand.\\ \\% & top-1 & voting & length rescoring \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

ctl = new["runs/gen_new/len_a0.0_p16"]
d3 = {k: v["diagnosis_test"]["3+"] for k, v in new.items()}
la = ctl["test"][T["la"]]
lo = orig["test"][T["la"]]
vs = {p["vs"]: p for p in la["paired"]}
vo = {p["vs"]: p for p in lo["paired"]}
m = {
    "LenGoldSteps": f"{d3['runs/gen_new/len_a0.0_p16']['mean_gold_steps']:.2f}",
    "LenTopStepsCtl": f"{d3['runs/gen_new/len_a0.0_p16']['mean_top_steps']:.2f}",
    "LenTopStepsMax": f"{max(v['mean_top_steps'] for v in d3.values()):.2f}",
    "LenShorterCtl": f"{100 * d3['runs/gen_new/len_a0.0_p16']['top1_shorter_than_gold']:.0f}",
    "LenGoldLenCtl": f"{100 * d3['runs/gen_new/len_a0.0_p16']['any_candidate_with_gold_length']:.0f}",
    "LenGoldLenMax": f"{100 * max(v['any_candidate_with_gold_length'] for v in d3.values()):.0f}",
    "LenCorrCtl": f"{100 * d3['runs/gen_new/len_a0.0_p16']['any_candidate_correct']:.0f}",
    "LenCorrMin": f"{100 * min(v['any_candidate_correct'] for v in d3.values()):.0f}",
    "LenCorrMax": f"{100 * max(v['any_candidate_correct'] for v in d3.values()):.0f}",
    "LenNewTop": f1(ctl["test"][T["top"]]["ea"]), "LenNewLA": f1(la["ea"]),
    "LenNewFixed": vs["beam top-1"]["fixed"], "LenNewBroke": vs["beam top-1"]["broke"],
    "LenNewP": f"{vs['beam top-1']['mcnemar_p']:.3f}",
    "LenOrigTop": f1(orig["test"][T["top"]]["ea"]), "LenOrigVote": f1(orig["test"][T["vote"]]["ea"]),
    "LenOrigLA": f1(lo["ea"]), "LenOrigVsVoteP": f"{vo['best original score']['mcnemar_p']:.2f}",
    "LenTooFewTop": ctl["test"][T["top"]]["mechanism"]["3+"].get("too_few_steps", 0),
    "LenTooFewLA": la["mechanism"]["3+"].get("too_few_steps", 0),
}
open("report/numbers_length.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
print(open("report/table_length.tex").read()); print(m)
