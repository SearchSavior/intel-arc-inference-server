#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Qwen3.8-Flash-Next routed experts: the error of smaller weight forms against the bf16 original, per layer, on the CPU.

    expert_forms.py --bf16 <original snapshot> --export <our int4 export> --golden <f32 golden files...>
                    --out <dir> [--layers 0-47] [--threads 22] [--ar3 <int3 export>]
    expert_forms.py --bf16 <original snapshot> --export <our int4 export> --overrides 2,23,45 --out <dir>
                    [--override-forms BF16,CB3,RTN3,RTN4,AR4] [--ar3 <int3 export>]

For each layer and each routed expert's three matrices (gate, up, down; groups run along the input dimension) every
form below is dequantised and compared with the bf16 weights:

    int4 AR        our AutoRound int4 g64 export (the reference row)
    int4 RTN g64   round to nearest from bf16 (what AutoRound gains at 4 bits)
    int3 from int4 RTN g64 of the export's dequantised weights (a conversion at load, no bf16 needed)
    int3 RTN g64 / g128   round to nearest from bf16
    int3 H g64     the same after a block-diagonal Hadamard-128 on the input dimension (W H; the kernel rotates x)
    cb H g64       the 8-level codebook +-{1, 3, 5, 8} x scale, rotated as above
    int3 H g64 mse / cb H g64 mse   the scale chosen a group from 11 clip ratios (1.0 .. 0.5) by the squared error
    int3 AR        --ar3: an AutoRound int3 g64 export (only the layers it holds)

Uniform int forms are AutoRound's symmetric "full range" rule: the group's largest magnitude maps to -2^(b-1), the
scale signed, levels -2^(b-1) .. 2^(b-1)-1 (f16 scale). The codebook's scale is the group's max |w| / 8 (f16).

Two numbers a form and layer:
  weight  the relative squared error ||W' - W||^2 / ||W||^2 of each expert (its three matrices together), averaged
          over the experts weighted by the routing profile's counts (the export's expert-profile.safetensors)
  output  the routed experts' sum (sum over the top-10 of w_k expert_k(x), the shared expert left out) with the form's
          weights against bf16's, on recorded f32 inputs: ||y' - y|| / ||y|| a row, median / mean / max over rows.
          The rows are the f32 reference's generated rows (--golden: qwen4exp_ref.py runs on our export, H.L* / moe.L*
          and route.ids / route.w recorded). The MoE input x is rebuilt from the layer output H.L and the MoE output
          moe.L: H' = H.L - moe.L x inject(H') by fixed-point iteration, x = the hyper-connection's mix of H'. The
          rebuild is checked a layer: the router's top-10 on x against the recorded route, and MoE(x) on the export's
          weights against moe.L (printed as route / cos).

Output: <out>/layers.tsv (one line a layer and form) and <out>/summary.txt (the mean over the layers).

--overrides L,L,...: instead of the table, write the listed layers' routed experts in whole forms for
qwen4exp_ref.py run --expert-override (the whole-model judge of a few blocks): <out>/<FORM>.L<l>.safetensors holding
`layers.<l>.gate_up_proj` f32 [E][2I][H] (gate rows first) and `layers.<l>.down_proj` f32 [E][H][I], dequantised and
rotated back. Forms: BF16 (the original), CB3 (cb H g64 mse), RTN3 (int3 RTN g64), RTN4 (int4 RTN g64), AR4 (the
export's own int4: the override's check - it must reproduce the plain export), AR3 (--ar3's layers).
fp32 throughout: bf16 matmul is ~1000x slower on an AVX2 CPU.
"""
import argparse
import glob
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

P = "model.language_model.layers."
CB = torch.tensor([-8.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 8.0])
RATIOS = [1.0 - 0.05 * i for i in range(11)]


class Snap:
    def __init__(self, d: str):
        self.dir = d
        with open(os.path.join(d, "model.safetensors.index.json"), encoding="utf-8") as f:
            self.wm = json.load(f)["weight_map"]
        self.h = {}

    def __contains__(self, k):
        return k in self.wm

    def _f(self, k):
        fn = self.wm[k]
        if fn not in self.h:
            self.h[fn] = safe_open(os.path.join(self.dir, fn), framework="pt", device="cpu")
        return self.h[fn]

    def get(self, k):
        return self._f(k).get_tensor(k)

    def rows(self, k, a, b):
        return self._f(k).get_slice(k)[a:b]


def deq_gptq(s: Snap, base: str, bits: int) -> torch.Tensor:
    """GPTQ qweight [K*bits/32][N] int32 (values packed along K, low bits first, crossing words for 3 bits), symmetric
    zero 2^(bits-1), scales [K/g][N] -> W [N][K] fp32 = (q - z) x scale."""
    qw, sc = s.get(base + ".qweight"), s.get(base + ".scales").float()
    w = qw.to(torch.int64) & 0xFFFFFFFF
    K = qw.shape[0] * 32 // bits
    bitpos = torch.arange(K) * bits
    word, off = bitpos // 32, bitpos % 32
    v = w[word] >> off.unsqueeze(1)
    spill = (off + bits > 32)
    if spill.any():
        nxt = w[torch.clamp(word + 1, max=w.shape[0] - 1)] << (32 - off).unsqueeze(1)
        v = torch.where(spill.unsqueeze(1), v | nxt, v)
    q = (v & ((1 << bits) - 1)).float() - (1 << (bits - 1))
    g = K // sc.shape[0]
    return (q.view(sc.shape[0], g, -1) * sc.unsqueeze(1)).flatten(0, 1).t().contiguous()


def hadamard(n: int = 128) -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def rot(W: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """W [.., N, K] -> W x blockdiag(H): each 128 inputs rotated (H symmetric and orthonormal: its own inverse)."""
    sh = W.shape
    return (W.reshape(*sh[:-1], sh[-1] // 128, 128) @ H).reshape(sh)


def grp(W, g):
    return W.reshape(*W.shape[:-1], W.shape[-1] // g, g)


def q_int(W, bits, g, ratio=1.0):
    """AutoRound's symmetric full-range rule (scale f16, signed), optionally the max scaled by `ratio`."""
    Wg = grp(W, g)
    mx, mn = Wg.amax(-1).clamp(min=0), Wg.amin(-1).clamp(max=0)
    maxq = 2 ** (bits - 1)
    mv = torch.where(mx < -mn, -mn, -mx) * ratio
    s = (mv / maxq).half().float()
    s = torch.where(s < 0, s.clamp(max=-1e-5), s.clamp(min=1e-5)).unsqueeze(-1)
    return (torch.clamp(torch.round(Wg / s), -maxq, maxq - 1) * s).reshape(W.shape)


def q_cb(W, g, ratio=1.0):
    Wg = grp(W, g)
    s = (Wg.abs().amax(-1) * ratio / 8).half().float().clamp(min=1e-8).unsqueeze(-1)
    t = Wg / s
    # nearest of the 8 levels: the midpoints -6.5, -4, -2, 0, 2, 4, 6.5
    idx = torch.bucketize(t, torch.tensor([-6.5, -4.0, -2.0, 0.0, 2.0, 4.0, 6.5]))
    return (CB[idx] * s).reshape(W.shape)


def q_mse(W, g, fn):
    Wg = grp(W, g)
    best, err = None, None
    for r in RATIOS:
        Q = grp(fn(W, r), g)
        e = (Q - Wg).pow(2).sum(-1, keepdim=True)
        if best is None:
            best, err = Q, e
        else:
            take = e < err
            best, err = torch.where(take, Q, best), torch.where(take, e, err)
    return best.reshape(W.shape)


def rms(x, w, eps, group=None):
    sh = x.shape
    if group:
        x = x.reshape(*sh[:-1], -1, group)
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return out.reshape(sh) * (1.0 + w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--golden", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="0-47")
    ap.add_argument("--threads", type=int, default=22)
    ap.add_argument("--chunk", type=int, default=32, help="experts a step")
    ap.add_argument("--ar3", default=None)
    ap.add_argument("--overrides", help="L,L,...: write these layers' experts for qwen4exp_ref.py --expert-override")
    ap.add_argument("--override-forms", default="BF16,CB3,RTN3,RTN4,AR4")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.overrides:
        write_overrides(a)
        return
    if not a.golden:
        ap.error("--golden is required for the table")
    lo, hi = (int(v) for v in a.layers.split("-"))
    os.makedirs(a.out, exist_ok=True)
    bf, ex = Snap(a.bf16), Snap(a.export)
    ar3 = Snap(a.ar3) if a.ar3 else None
    with open(os.path.join(a.export, "config.json"), encoding="utf-8") as f:
        tc = json.load(f)["text_config"]
    Hd, hc, E, I, k, eps = tc["hidden_size"], tc["hc_count"], tc["num_experts"], tc["moe_intermediate_size"], \
        tc["num_experts_per_tok"], tc["rms_norm_eps"]
    with safe_open(os.path.join(a.export, "expert-profile.safetensors"), framework="pt") as f:
        counts = f.get_tensor("counts").double()
    gold = [safe_open(p, framework="pt") for p in a.golden]
    H128 = hadamard()

    forms = {
        "int4 AR": None,
        "int4 RTN g64": lambda W: q_int(W, 4, 64),
        "int3 from int4": None,
        "int3 RTN g64": lambda W: q_int(W, 3, 64),
        "int3 RTN g128": lambda W: q_int(W, 3, 128),
        "int3 H g64": lambda W: rot(q_int(rot(W, H128), 3, 64), H128),
        "cb H g64": lambda W: rot(q_cb(rot(W, H128), 64), H128),
        "int3 H g64 mse": lambda W: rot(q_mse(rot(W, H128), 64, lambda X, r: q_int(X, 3, 64, r)), H128),
        "cb H g64 mse": lambda W: rot(q_mse(rot(W, H128), 64, lambda X, r: q_cb(X, 64, r)), H128),
    }
    if ar3:
        forms["int3 AR"] = None
    names = list(forms)
    tsv = open(os.path.join(a.out, "layers.tsv"), "a", encoding="utf-8")
    if tsv.tell() == 0:
        tsv.write("layer\tform\tweight_rel_sq\tout_median\tout_mean\tout_p90\tout_max\trows\troute_match\tmoe_cos\n")
    for L in range(lo, hi + 1):
        t0 = time.time()
        b = f"{P}{L}."
        if ar3 and f"{b}mlp.experts.0.gate_proj.qweight" not in ar3:
            forms.pop("int3 AR", None)
        elif ar3:
            forms["int3 AR"] = None
        names = list(forms)
        # --- the recorded MoE inputs of this layer
        xs, ids, ws, moes = [], [], [], []
        for g in gold:
            m = g.metadata()
            r0 = int(m["act_row0"])
            Hout = g.get_tensor(f"H.L{L}").float()
            mo = g.get_tensor(f"moe.L{L}").float()
            n = Hout.shape[0]
            ids.append(g.get_tensor(f"route.ids.L{L}")[r0:r0 + n].long())
            ws.append(g.get_tensor(f"route.w.L{L}")[r0:r0 + n].float())
            xs.append((Hout, mo))
        hcw = {s: ex.get(f"{b}mlp_hyper_connection.{s}.weight").float()
               for s in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")}

        def mix(Hp):
            hn = rms(Hp, hcw["hc_norm"], eps, Hd)
            mw = torch.sigmoid(F.silu(hn @ hcw["input_mix_weight_down"].t() / hc) @ hcw["input_mix_weight_up"].t())
            x = (mw.unflatten(-1, (hc, Hd)) * hn.unflatten(-1, (hc, Hd))).mean(-2)
            inj = 2 * torch.sigmoid(hn @ hcw["block_inject_weight"].t() / hc)
            return x, inj

        X = []
        for Hout, mo in xs:
            Hp = Hout.clone()
            for _ in range(8):
                _, inj = mix(Hp)
                Hp = Hout - (mo.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
            X.append(mix(Hp)[0])
        X, ids, ws, moe_rec = torch.cat(X), torch.cat(ids), torch.cat(ws), torch.cat([m for _, m in xs])
        R = X.shape[0]
        # check the rebuild: the router's top-10 and the MoE output on the export's weights
        gw = ex.get(f"{b}mlp.gate.weight").float()
        pr = torch.softmax(X @ gw.t(), -1)
        top = pr.topk(k, -1).indices
        route_match = (torch.sort(top, -1).values == torch.sort(ids, -1).values).all(-1).float().mean().item()
        sh = {s: deq_gptq(ex, f"{b}mlp.shared_expert.{s}", 4) for s in ("gate_proj", "up_proj", "down_proj")}
        shared = (F.silu(X @ sh["gate_proj"].t()) * (X @ sh["up_proj"].t())) @ sh["down_proj"].t()
        shared = torch.sigmoid(X @ ex.get(f"{b}mlp.shared_expert_gate.weight").float().t()) * shared

        num = {f: torch.zeros(E, dtype=torch.float64) for f in names}
        den = torch.zeros(E, dtype=torch.float64)
        Y = {f: torch.zeros(R, Hd) for f in names}
        Yref = torch.zeros(R, Hd)
        for e0 in range(0, E, a.chunk):
            e1 = min(E, e0 + a.chunk)
            gu = bf.rows(f"{b}mlp.experts.gate_up_proj", e0, e1).float()
            dn = bf.rows(f"{b}mlp.experts.down_proj", e0, e1).float()
            ref = {"gate": gu[:, :I], "up": gu[:, I:], "down": dn}
            q4 = {s: torch.stack([deq_gptq(ex, f"{b}mlp.experts.{e}.{s}_proj", 4) for e in range(e0, e1)])
                  for s in ("gate", "up", "down")}
            den[e0:e1] = sum(ref[s].pow(2).sum((-1, -2)).double() for s in ref)
            for f in names:
                if f == "int4 AR":
                    W = q4
                elif f == "int3 from int4":
                    W = {s: q_int(q4[s], 3, 64) for s in q4}
                elif f == "int3 AR":
                    W = {s: torch.stack([deq_gptq(ar3, f"{b}mlp.experts.{e}.{s}_proj", 3) for e in range(e0, e1)])
                         for s in ("gate", "up", "down")}
                else:
                    W = {s: forms[f](ref[s]) for s in ref}
                num[f][e0:e1] = sum((W[s] - ref[s]).pow(2).sum((-1, -2)).double() for s in ref)
                for e in range(e0, e1):
                    rr, kk = (ids == e).nonzero(as_tuple=True)
                    if rr.numel() == 0:
                        continue
                    x = X[rr]
                    j = e - e0
                    o = (F.silu(x @ W["gate"][j].t()) * (x @ W["up"][j].t())) @ W["down"][j].t()
                    Y[f].index_add_(0, rr, o * ws[rr, kk].unsqueeze(-1))
                    if f == names[0]:
                        o = (F.silu(x @ ref["gate"][j].t()) * (x @ ref["up"][j].t())) @ ref["down"][j].t()
                        Yref.index_add_(0, rr, o * ws[rr, kk].unsqueeze(-1))
        moe_cos = F.cosine_similarity(Y["int4 AR"] + shared, moe_rec, dim=-1).median().item()
        c = counts[L]
        for f in names:
            wrel = float((c * num[f] / den).sum() / c.sum())
            orel = ((Y[f] - Yref).norm(dim=-1) / Yref.norm(dim=-1)).double()
            q = torch.quantile(orel, torch.tensor([0.5, 0.9], dtype=torch.float64))
            tsv.write(f"{L}\t{f}\t{wrel:.6g}\t{q[0]:.6g}\t{orel.mean():.6g}\t{q[1]:.6g}\t{orel.max():.6g}\t{R}"
                      f"\t{route_match:.4f}\t{moe_cos:.6f}\n")
        tsv.flush()
        print(f"L{L}: {time.time() - t0:.0f}s rows {R} route {route_match:.3f} cos {moe_cos:.5f} | " +
              " | ".join(f"{f} {float((c * num[f] / den).sum() / c.sum()):.4g}" for f in names), flush=True)
    tsv.close()
    summarize(a.out)


def write_overrides(a):
    from safetensors.torch import save_file
    bf, ex = Snap(a.bf16), Snap(a.export)
    ar3 = Snap(a.ar3) if a.ar3 else None
    with open(os.path.join(a.export, "config.json"), encoding="utf-8") as f:
        tc = json.load(f)["text_config"]
    Hd, E, I = tc["hidden_size"], tc["num_experts"], tc["moe_intermediate_size"]
    H128 = hadamard()
    fn = {
        "BF16": lambda W: W,
        "CB3": lambda W: rot(q_mse(rot(W, H128), 64, lambda X, r: q_cb(X, 64, r)), H128),
        "RTN3": lambda W: q_int(W, 3, 64),
        "RTN4": lambda W: q_int(W, 4, 64),
        "AR4": None,
        "AR3": None,
    }
    forms = a.override_forms.split(",")
    bad = [f for f in forms if f not in fn or (f == "AR3" and not ar3)]
    if bad:
        raise SystemExit(f"--override-forms: {bad} (known: {list(fn)}; AR3 needs --ar3)")
    os.makedirs(a.out, exist_ok=True)
    for L in (int(v) for v in a.overrides.split(",")):
        t0 = time.time()
        b = f"{P}{L}."
        out = {f: (torch.empty(E, 2 * I, Hd), torch.empty(E, Hd, I)) for f in forms}
        for e0 in range(0, E, a.chunk):
            e1 = min(E, e0 + a.chunk)
            gu = bf.rows(f"{b}mlp.experts.gate_up_proj", e0, e1).float()
            dn = bf.rows(f"{b}mlp.experts.down_proj", e0, e1).float()
            ref = {"gate": gu[:, :I], "up": gu[:, I:], "down": dn}
            for f in forms:
                if f in ("AR4", "AR3"):
                    src, bits = (ex, 4) if f == "AR4" else (ar3, 3)
                    W = {s: torch.stack([deq_gptq(src, f"{b}mlp.experts.{e}.{s}_proj", bits) for e in range(e0, e1)])
                         for s in ("gate", "up", "down")}
                else:
                    W = {s: fn[f](ref[s]) for s in ref}
                out[f][0][e0:e1] = torch.cat([W["gate"], W["up"]], 1)
                out[f][1][e0:e1] = W["down"]
        for f in forms:
            path = os.path.join(a.out, f"{f}.L{L}.safetensors")
            save_file({f"layers.{L}.gate_up_proj": out[f][0], f"layers.{L}.down_proj": out[f][1]}, path + ".partial")
            os.replace(path + ".partial", path)
        print(f"L{L}: {', '.join(forms)} written in {time.time() - t0:.0f}s", flush=True)


def summarize(out):
    rows = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(out, "layers.tsv"), encoding="utf-8")][1:]
    by = {}
    for r in rows:
        by.setdefault(r[1], []).append(r)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("form\tlayers\tweight_rel_sq mean\tout_median mean\tout_mean mean\tout_max max\n")
        for form, rs in by.items():
            n = len(rs)
            f.write(f"{form}\t{n}\t{sum(float(r[2]) for r in rs) / n:.5g}\t{sum(float(r[3]) for r in rs) / n:.5g}"
                    f"\t{sum(float(r[4]) for r in rs) / n:.5g}\t{max(float(r[6]) for r in rs):.5g}\n")
    print(open(os.path.join(out, "summary.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
