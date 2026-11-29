"""[GPU] Beam-decode dev and test with several length-aware search settings from ONE checkpoint.

A variant is named ``a<alpha>_p<pool>``:  ``a0.0_p16`` is ordinary beam search (the control),
``a1.0_p32`` keeps 32 finished hypotheses chosen by mean log-probability per token
(see ProgramGenerator.generate_beam).  The active beam width is ``--beam`` for every variant.

Usage (checkpoint produced by 06_train_generator.py):
  python scripts/16_length_aware_decode.py --ckpt runs/gen_new --retrieval released \
      --variants a0.0_p16 a0.5_p16 a1.0_p16 a1.0_p32
Writes <ckpt>/len_<variant>/beams_{dev,test}.json in the format of 09_beam_decode.py, so scripts
10, 13 and 14 read them unchanged.
"""
import argparse
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from finqadiag.data import load_all  # noqa: E402
from finqadiag.generator import ProgramGenerator, build_items, predict_beam  # noqa: E402
from finqadiag.selectors import load_ranked, released_ranked, topk_selector  # noqa: E402
from finqadiag.train import get_device, load_backbone  # noqa: E402


def parse_variant(v):
    m = re.fullmatch(r"a([0-9.]+)_p(\d+)", v)
    if not m:
        raise SystemExit(f"bad variant '{v}': expected a<alpha>_p<pool>, e.g. a1.0_p32")
    return float(m.group(1)), int(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--ckpt", required=True, help="dir containing generator.pt")
    ap.add_argument("--retrieval", default="released")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--variants", nargs="+", default=["a0.0_p16", "a0.5_p16", "a1.0_p16", "a1.0_p32"])
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--max_len", type=int, default=512, help="encoder input length")
    ap.add_argument("--max_decode_len", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    variants = [(v, *parse_variant(v)) for v in a.variants]

    D = load_all(a.data)
    if a.limit:
        D = {k: v[:a.limit] for k, v in D.items()}
    enc, tok = load_backbone(a.model)
    model = ProgramGenerator(enc, dim=a.dim)
    device = get_device()
    model.load_state_dict(torch.load(os.path.join(a.ckpt, "generator.pt"), map_location=device))
    model.to(device)
    items = {}
    for split in ("dev", "test"):
        ranked = released_ranked(D[split]) if a.retrieval == "released" else \
            load_ranked(os.path.join(a.retrieval, f"ranked_{split}.json"))
        items[split] = build_items(tok, D[split], topk_selector(ranked, a.topk), a.max_len, with_targets=False)
    for name, alpha, pool in variants:
        out = os.path.join(a.ckpt, f"len_{name}")
        os.makedirs(out, exist_ok=True)
        for split in ("dev", "test"):
            t0 = time.time()
            preds = predict_beam(model, tok, items[split], device, beam=a.beam, max_len=a.max_decode_len,
                                 length_alpha=alpha, pool=pool)
            json.dump(preds, open(os.path.join(out, f"beams_{split}.json"), "w"))
            print(f"{name} {split}: {len(preds)} questions, beam {a.beam}, alpha {alpha}, pool {pool}, "
                  f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
