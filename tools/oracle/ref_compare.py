#!/usr/bin/env python3
"""Two f32 references of the same forced contexts against each other: a GPU run (device.py) against the CPU's.

    ref_compare.py <dir A> <dir B> [--keys REGEX] [--vocab-used N]

For every <key>.golden.safetensors in both directories, over the `logits` rows from the last prompt row (metadata
n_prompt - 1; a file whose logits start earlier, logits_row0, is cut there), row j the decision of forced id j: the
largest |logit A - logit B| (absolute, and in bf16 ulps of the row's top - the unit of the judges' one-ulp tie rule
and their 8-ulp near-miss rule), the rows whose argmax differs, KL(A || B) of the softmax (mean and largest), and the
judge's verdict on the forced id (serve_judge.py judge_row: the f32 top, every exact tie, or every id
within one bf16 ulp of a top whose runner-up is within that ulp) - the rows where A and B rule differently.
Exit 0 when no verdict differs, 1 otherwise.
"""
import argparse
import math
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402


def bf16_ulp(v: torch.Tensor) -> torch.Tensor:
    return torch.exp2(torch.frexp(v.abs()).exponent.double() - 8)


def accepts(row: torch.Tensor, fid: int) -> bool:
    """serve_judge.py judge_row / row_accepts on one f32 row."""
    top_v = row.max()
    tied = (row == top_v).nonzero().flatten()
    top = int(tied[0])
    ulp = float(bf16_ulp(top_v))
    if tied.numel() == 1:
        rest = row.clone()
        rest[top] = -math.inf
        if float(top_v) - float(rest.max()) <= ulp:
            tied = ((top_v.double() - row.double()) <= ulp).nonzero().flatten()
    return fid == top if tied.numel() == 1 else fid in set(tied.tolist())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--keys", default=".")
    ap.add_argument("--vocab-used", type=int, default=248077)
    a = ap.parse_args()
    keys = sorted(f[: -len(".golden.safetensors")] for f in os.listdir(a.a) if f.endswith(".golden.safetensors")
                  and os.path.exists(os.path.join(a.b, f)) and re.search(a.keys, f))
    if not keys:
        print("no key in both directories")
        return 2
    bad = 0
    for k in keys:
        t = {}
        for side, d in (("a", a.a), ("b", a.b)):
            with safe_open(os.path.join(d, f"{k}.golden.safetensors"), framework="pt") as h:
                m = h.metadata()
                skip = int(m["n_prompt"]) - 1 - int(m.get("logits_row0", int(m["n_prompt"]) - 1))
                t[side] = (h.get_tensor("logits")[skip:].double(), h.get_tensor("tokens").tolist())
        (la, ta), (lb, tb) = t["a"], t["b"]
        if la.shape != lb.shape or ta != tb:
            print(f"{k}: logits {list(la.shape)} / {list(lb.shape)}, forced ids equal {ta == tb} - not comparable")
            bad += 1
            continue
        u = min(a.vocab_used, la.shape[1])
        la, lb = la[:, :u], lb[:, :u]
        d = (la - lb).abs()
        ulp = bf16_ulp(la.max(-1).values)
        top_a, top_b = la.argmax(-1), lb.argmax(-1)
        kl = (torch.softmax(la, -1) * (torch.log_softmax(la, -1) - torch.log_softmax(lb, -1))).sum(-1)
        force = ta + [None]      # the last row decides the id after the forced ones: no verdict
        verdict = [r for r, fid in enumerate(force) if fid is not None
                   and accepts(la[r].float(), fid) != accepts(lb[r].float(), fid)]
        bad += bool(verdict)
        print(f"{k}: {la.shape[0]} rows; max |dlogit| {float(d.max()):.3g} ({float((d.max(-1).values / ulp).max()):.3g} "
              f"bf16 ulp of the top); argmax differs on {int((top_a != top_b).sum())} rows; KL mean "
              f"{float(kl.mean()):.3g} max {float(kl.max()):.3g}; judge verdict differs on {len(verdict)} rows"
              + (f" {verdict[:10]}" if verdict else ""))
    print(f"{len(keys)} contexts, {bad} with a differing verdict")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
