# Diagnosing and Repairing Multi-Step Reasoning Failures in FinQA

Course project, ECE 592 / CSC 591 (Advanced Topics in Deep Learning), NC State University. Solo project by Sameeksha Keshav.

I reimplement a FinQANet-style retriever + program generator for numerical question answering over financial reports
(FinQA, Chen et al., EMNLP 2021), build a multi-axis error taxonomy, and test one repair (beam search with
execution-guided reranking). The report is in `report/final.pdf` (source `report/final.tex`).

## Headline results (test set, 1,147 questions, `roberta-base`, released retrieval)

| | EA | PA |
|---|---|---|
| Generator, 4 training runs (mean ± sd) | 60.6 ± 0.7 | 58.7 ± 0.6 |
| Same generator with gold evidence handed over | about +0.4 | about +0.3 |
| Beam search (16), top-1 | 61.5 | 59.5 |
| + answer-voting reranker (dev-selected) | 61.9 | 59.8 |
| + learned reranker (dev-trained) | 62.1 | 60.0 |
| Voting over 3 independently trained models | 62.4 | – |
| Oracle: right answer among top-16 beams | 80.3 | – |

Length-aware scoring and search (final report): on a retrained generator, ordinary beam top-1 gives 60.9 EA, length-aware
search leaves it unchanged, and dev-selected length rescoring is worse (60.1, p = 0.006); the premature-stopping errors are
not caused by the length bias of the beam score. Accuracy by evidence type: table 69 / text 51 / hybrid 41 EA.

Published FinQANet (RoBERTa-large): 61.24 EA / 58.86 PA. Reranking gains are small and not statistically significant;
see the report. All numbers can be regenerated from `results/` and `runs/` with the commands below.

## What is my own code and what is not

**Written by me (everything in `src/`, `scripts/`, `tests/`, `notebooks/`):** the DSL parser and executor, the metrics,
data loading and label-free serialization, operand grounding, the retriever and generator models and their training
loops, beam search, both rerankers, the error taxonomy and the error-mechanism classifier, all analysis and plotting
scripts, and the tests. I did not copy or adapt any open-source FinQA implementation; the FinQANet *design* follows
the FinQA paper.

**Not mine:**

| Item | Source | How it is used |
|---|---|---|
| FinQA `train/dev/test.json` | https://github.com/czyssrs/FinQA (public dataset) | data only, downloaded by `scripts/00_download_data.sh`; not stored in this repo |
| Released retriever rankings (the retriever fields inside those json files) | FinQA release | analysed in `scripts/02`, `04`; used as a fixed evidence selector. Provenance (which checkpoint) is not documented |
| RoBERTa weights, `transformers`, `torch`, `scikit-learn`, `numpy`, `matplotlib` | libraries | pretrained encoder and standard tooling |
| `report/neurips_2024.sty` | NeurIPS 2024 style files | report formatting |

## Repository layout

```
src/finqadiag/      library code (reference below)
scripts/            command-line entry points, numbered in the order they are used
tests/              80 pytest tests (CPU, no pretrained weights needed)
notebooks/          Kaggle/Colab runbooks for the GPU steps
results/            JSON/CSV outputs of the analyses (inputs to the report tables)
runs/               predictions, beams, rankings and training histories of the GPU runs (no checkpoints)
report/             final.tex / final.pdf, generated tables and figures, bibliography
```

## Library reference (`src/finqadiag/`)

**`dsl.py`** — the FinQA program language.
- `Step` (op, args): one program step. `ProgramError`: malformed program. `ExecError`: well-formed but not executable (bad reference, division by zero).
- `parse_program(text)` / `parse_tokens(tokens)`: parse program text or a generated token list into steps (depth-aware comma splitting).
- `program_to_tokens(steps)`: flatten steps into the token sequence the generator produces (ends with `EOF`).
- `str_to_num(s)`, `cell_value(cell)`: parse numbers as they appear in FinQA text and table cells (percent, parentheses, thousands separators).
- `execute(steps, table)` / `try_execute(...)`: run a program against the table; `try_execute` returns `None` instead of raising.
- `canonical(steps, leaf)`: nested symbolic form of the final step (commutative operands sorted, independent step order ignored); used for program accuracy.
- `skeleton(steps)`: canonical form with document operands masked (operators and constants only); used to separate structure errors from operand errors.

**`metrics.py`** — `answers_match` (compare after rounding to 5 decimals, yes/no), `gold_answer`, `execution_correct` (EA), `program_correct` (PA; a constant equals a copied number of the same value, a documented leniency).

**`data.py`** — `Example` (question, pre/post text, table, gold program and steps, gold fact ids, released ranking; methods `texts`, `fact_ids`, `fact_text`, `facts`), `row_to_text` (label-free table-row serialization, identical for gold and non-gold rows), `load_split`, `load_all` (drop gold ids that point at non-existent facts, merge the released table/text rankings).

**`grounding.py`** — turns selected facts into a generator input and copyable operand candidates. `Candidate`; `ordered_fact_ids` (fixed, label-free fact order); `build_input` (question, fact text, number and row-label candidates with character offsets); `gold_token_targets` (gold program as targets over reserved tokens / candidates); `operand_coverage` (how many gold document operands can be copied from given facts).

**`selectors.py`** — which facts the generator sees: `released_ranked`, `topk_selector`, `train_selector` (top-k ∪ gold), `oracle_selector` (gold + best non-gold up to k), `save_ranked`, `load_ranked`.

**`retriever.py`** — `FactScorer` (encoder + classification head on the first token), `make_pairs` (gold facts as positives, uniformly sampled negatives, resampled every epoch), `encode_pairs`, `rank_facts` (score and rank every fact of every example).

**`generator.py`** — `ProgramGenerator`: encoder + LSTM decoder with attention whose output is one softmax over reserved tokens (operators, parentheses, constants, step references, EOF) and copy candidates; `forward` computes the marginal loss over duplicate-valued candidates; `generate` is greedy decoding; `generate_beam` is beam search returning hypotheses with log-probabilities (optional `length_alpha` / `pool`: length-aware search that keeps hypotheses chosen by `logp / n_tokens**alpha`, see script 16). `GenItem`, `encode_item` (fast-tokenizer offsets → candidate token spans), `collate`, `build_items`, `indices_to_tokens`, `tokens_to_steps`, `predict` (greedy), `predict_beam`.

**`train.py`** — `set_seed`, `get_device`, `load_backbone`, `train_retriever` / `evaluate_retriever` (best checkpoint by dev top-5 full recall), `train_generator` / `evaluate_generator` (AdamW, warm-up + linear decay, mixed precision, best checkpoint by dev EA).

**`taxonomy.py`** — the error taxonomy. Gold-derived axes (`gold_axes`: steps 1/2/3+, evidence modality via `modality`, operator family via `op_family`, number of gold facts); prediction-derived axes (`retrieval_status`: complete/partial/miss, `error_type`: non-executable/structure/operand via skeletons, `rel_err_bin`, failure **locus** from the oracle-evidence counterfactual); `tag_example`, `tags_from_predictions`, `locus_totals`, `breakdown`, `retrieval_breakdown`, `chance_full_recall` (hypergeometric chance level).

**`mechanisms.py`** — `mechanism(pred, gold)`: why a wrong program is wrong (unparsable, too few / too many steps, wrong operator, swapped arguments, wrong constant, wrong step reference, wrong operand).

**`rerank.py`** — execution-guided reranking of beam candidates (no torch): `executed`, `select` (modes `top1`, `exec_top1`, `marginal` answer voting with temperature), `evaluate`, `oracle_at_k`, `per_example_correct`; length-aware scoring `score = logp / n_tokens**alpha + beta * n_tokens`: `prepare`, `adjusted_score`, `select_adjusted`, `evaluate_prepared`.

**`stats.py`** — paired comparison of two systems on the same questions: `paired_counts` (fixed / broke), `mcnemar_exact`, `paired_bootstrap_ci`.

**`learned_rerank.py`** — learned reranker: `build_rows` (38 features per executable candidate), `build_dataset`, `pick` (classifier chooses the answer, the generator's most probable program with that answer is returned).

**`tiny.py`** — tiny offline tokenizer/encoder used only by CPU smoke tests; never for reported results.

## Scripts (`scripts/`)

| Script | What it does | Needs |
|---|---|---|
| `00_download_data.sh` | fetch the three FinQA json files into `data/raw/` | internet |
| `01_validate_dsl.py` | every gold program re-executes to the stored answer (8,281/8,281) | CPU |
| `01b_validate_preprocessing.py` | my row serialization vs the dataset's own text; operand coverage of gold programs | CPU |
| `02_retrieval_analysis.py` | released-retriever full recall by taxonomy axis vs chance | CPU |
| `03_dataset_stats.py` | split statistics and dataset figure | CPU |
| `04_plot_retrieval.py` | recall@k figure and failure share by modality | CPU |
| `05_train_retriever.py` | train my retriever, write rankings for train/dev/test | GPU |
| `06_train_generator.py` | train the generator, write greedy predictions with top-k and with oracle evidence | GPU |
| `07_taxonomy_report.py` | taxonomy tables (CSV/JSON) and figure from a predictions file | CPU |
| `08_make_report_numbers.py` | LaTeX number macros and tables from `results/` | CPU |
| `09_beam_decode.py` | beam-decode dev/test with a trained checkpoint | GPU |
| `10_rerank_eval.py` | beam top-1 vs voting reranker, k and temperature chosen on dev, oracle@k, per-axis | CPU |
| `11_learned_rerank.py` | learned reranker trained on dev beams, evaluated once on test; also writes the reranked test programs | CPU |
| `13_taxonomy_reranked.py` | taxonomy (locus, error type, mechanism, per-axis EA) on beam top-1 vs voting vs learned reranked predictions | CPU |
| `12_phase2_analysis.py` | error mechanisms, multi-model voting, oracle@k figure, report tables | CPU |
| `14_length_aware_rescoring.py` | length-aware rescoring of saved beams (`logp / n**alpha + beta * n`): what rescoring could fix, dev-selected setting, one test evaluation, paired tests, mechanisms | CPU |
| `15_modality_breakdown.py` | accuracy and failure mechanism by evidence type (table / text / hybrid) × program length; writes `report/table_modality.tex` | CPU |
| `17_length_report_tables.py` | LaTeX table and number macros for the length-aware experiments (`report/table_length.tex`, `numbers_length.tex`) | CPU |
| `16_length_aware_decode.py` | beam-decode dev/test with several length-aware *search* settings (`a<alpha>_p<pool>`) from one checkpoint | GPU |

## Reproduce

CPU part (tests, validation, analyses of the released retrieval):

```bash
pip install -r requirements.txt
bash scripts/00_download_data.sh
python -m pytest -q
python scripts/01_validate_dsl.py
python scripts/01b_validate_preprocessing.py
python scripts/02_retrieval_analysis.py
python scripts/03_dataset_stats.py
python scripts/04_plot_retrieval.py
```

GPU part (Kaggle T4; `notebooks/run_on_colab.ipynb` and `notebooks/run_phase2_kaggle.ipynb` run exactly these):

```bash
python scripts/05_train_retriever.py --model roberta-base --out runs/retriever            # ~30 min
python scripts/06_train_generator.py --model roberta-base --retrieval released --seed 0 --out runs/gen_released   # ~55 min
python scripts/06_train_generator.py --model roberta-base --retrieval runs/retriever --out runs/gen_mine
python scripts/07_taxonomy_report.py --pred runs/gen_released/pred_test.json \
       --oracle runs/gen_released/pred_test_oracle.json --name released
python scripts/09_beam_decode.py --ckpt runs/gen_released --retrieval released --beam 16
```

Phase 2 analysis from the saved outputs (CPU, no GPU needed):

```bash
python scripts/10_rerank_eval.py --beams runs/gen_beam --name released
python scripts/11_learned_rerank.py --beams runs/gen_beam --name released
python scripts/12_phase2_analysis.py
python scripts/13_taxonomy_reranked.py
python scripts/08_make_report_numbers.py
cd report && pdflatex final && bibtex final && pdflatex final && pdflatex final
```

Length-aware experiments (final report). Rescoring and the modality table need no GPU:

```bash
python scripts/14_length_aware_rescoring.py --beams runs/gen_beam --name released
python scripts/15_modality_breakdown.py
```

Length-aware beam *search* needs a checkpoint (the earlier one was not saved), so it retrains the generator once
and decodes four variants from it (`notebooks/run_length_aware_kaggle.ipynb`, about 1 h 45 min on a T4):

```bash
python scripts/06_train_generator.py --model roberta-base --retrieval released --seed 0 --out runs/gen_new
python scripts/16_length_aware_decode.py --ckpt runs/gen_new --retrieval released \
       --variants a0.0_p16 a0.5_p16 a1.0_p16 a1.0_p32
python scripts/14_length_aware_rescoring.py --name len_search --beams runs/gen_new/len_a0.0_p16 \
       runs/gen_new/len_a0.5_p16 runs/gen_new/len_a1.0_p16 runs/gen_new/len_a1.0_p32
```

Defaults used for the reported runs: `roberta-base`, retriever 3 epochs / lr 2e-5 / 3 negatives per positive /
max length 256; generator 15 epochs / batch 8 × 2 accumulation / encoder lr 2e-5, decoder lr 1e-3 / hidden size 512 /
max length 512 / top-5 facts; mixed precision. GPU training is not bit-for-bit reproducible, so two runs with the same
seed differ by a few tenths of a point (the repeat of seed 0 in the report shows this).

## Data and checkpoints

`data/raw/` is not stored in the repository (run `scripts/00_download_data.sh`). Model checkpoints (`*.pt`) are not
stored either; `runs/` holds predictions, beams, rankings and training histories, which is all the CPU analyses need.
