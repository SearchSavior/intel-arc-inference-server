#!/usr/bin/env python3
"""the M1 data for qwen4exp_mtp_test - MTP port (qwen4exp_mtp.py MtpHead, vLLM's form) on the
engine-format head, both pre_fc_norm_hidden forms.

    python3 tools/oracle/qwen4exp_mtp_fixture.py <checkpoint> <out dir>
        [--samples 8] [--ids prompt.ids] [--R model|random] [--layers N] [--ple int8:<dir>|bf16] [--seed 7]
        [--dtype bf16|fp32] [--R-from <fixture>] [--hc int8]

Per sample i: R_i (bf16 [10240], the main model's pre-mixer 4-stream H of prompt row i under --R model - the
reference's own forward of the first `samples` prompt ids, layer-streamed - or a seeded normal draw under --R
random) and t_i (the next prompt id, the head's step-0 token), then chain(R_i, [t_{i-1}, t_i], k=3, share_sel=True):
the head's steps at positions 0, 1, 2 on an empty head cache - step 0 on (R_i, t_i), steps 1 and 2 on their own
pre-mixer H and the previous step's argmax, attending step 0's selection (the ruled form) - exactly what
the engine runs after one prefilled id with R_0 replaced (Qwen4ExpEngine::write_mtp_R) and draft(3).

The head is the ENGINE's: its routed experts are the checkpoint's bf16 experts RTN-quantised to int4 g64 at load
(loader::rtn_int4_g64, rule) - here quantised and dequantised the same way (ornith_ref.rtn_int4_g64's
formula: per output row and 64-group, s16 = f16(2 amax / 15), q = clamp(rint(w / s16) + 8, 0, 15)); its dense and
shared arms stay bf16 (loader::q4_mtp_desc).

--dtype fp32 --R-from <out dir of a bf16 run>/mtp_single.safetensors: the head in fp32 on the bf16 run's own R and
t_i (no main-model forward) - the head's precision spread on the same inputs, the bar the engine's M1 is held to on
real weights (qwen4exp_mtp_test reads mtp_single.f32.safetensors beside the bf16 file). Writes mtp_<norm>.f32.safetensors.
--hc int8 (with --dtype fp32): the head's hyper-connection mixers as the engine's int8 form - the fp32 chain the
engine's arithmetic is judged against when its int8 mixers are counted as the format, not as error. Writes
mtp_<norm>.hc8.f32.safetensors.

Writes <out dir>/mtp_single.safetensors and mtp_per_stream.safetensors:
  R       BF16 [S][10240]     the head's step-0 R
  tokens  I32  [S]            t_i
  logits  F32  [S][3][V]      each step's logits (the model dtype's values widened)
  draft   I32  [S][3]         each step's argmax (the reference's chain)
  M       BF16 [S][10240]     the last step's pre-mixer H
Run in the oracle image (b70-oracle; memory capped: the head's layer is resident, its experts lazy).
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import importlib.util  # noqa: E402

import torch  # noqa: E402


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ref = _load("qwen4exp_ref")
mtp = _load("qwen4exp_mtp")
K = 3


def premixer_rows(ckpt: str, tc, ids, ple_spec: str) -> torch.Tensor:
    ple = ref.ple_table(ref.ple_source(ckpt, ple_spec), tc)
    model, pf, _ = ref.build_streamed(ckpt, tc, ple=ple)
    step = ref.layer_major(model, pf)
    return step([(list(ids), 0, {})])[0], model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--ids", default=os.path.join(_HERE, "..", "..", "tests", "golden", "prompts", "q4exp_short.ids"))
    ap.add_argument("--R", choices=("model", "random"), default="model")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--ple", default="")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--R-from", dest="R_from", default="", help="a fixture whose R and tokens the head runs on")
    ap.add_argument("--hc", choices=("bf16", "int8"), default="bf16", help="the head's mixers bf16 or int8 (fp32 only)")
    a = ap.parse_args()
    if a.hc == "int8" and a.dtype != "fp32":
        ref.die("--hc int8 is a quantisation-aware fp32 chain: use --dtype fp32")
    torch.manual_seed(a.seed)
    tc = ref.text_config(a.checkpoint, a.layers, dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[a.dtype])
    S = a.samples
    prompt = ref.read_ids(a.ids)[: S + 1]
    if len(prompt) < S + 1:
        ref.die(f"{a.ids}: {len(prompt)} ids, {S + 1} needed")
    H, hcn = tc.hidden_size, tc.hc_count
    model = None
    if a.R_from:
        from safetensors import safe_open
        with safe_open(a.R_from, "pt") as f:
            R, toks_from = f.get_tensor("R"), f.get_tensor("tokens").to(torch.int64)
        if R.shape[0] < S:
            ref.die(f"{a.R_from}: {R.shape[0]} samples, {S} asked")
        R = R[:S]
    elif a.R == "model":
        ck = a.checkpoint.rstrip("/")
        side = next((p for p in (ck + "/ple-int8", ck + "-ple-int8") if os.path.isdir(p)), None)
        ple_spec = a.ple or (f"int8:{side}" if side else "bf16")
        R_all, model = premixer_rows(a.checkpoint, tc, prompt, ple_spec)
        R = R_all[:S].to(torch.bfloat16)
    else:
        R = (torch.randn(S, hcn * H) * 0.5).to(torch.bfloat16)
    toks = toks_from[:S] if a.R_from else torch.tensor(prompt[1: S + 1], dtype=torch.int64)
    os.makedirs(a.out, exist_ok=True)
    from safetensors.torch import save_file
    # an export with int4 head experts (an RTN or AutoRound export) loads them as they are; bf16 ones the loader
    # RTN-quantises (loader::rtn_int4_g64), so the head here quantises them the same way
    int4 = "mtp.layers.0.mlp.experts.0.gate_proj.qweight" in set(ref.Ckpt(a.checkpoint).keys())
    for norm in mtp.NORMS:
        head = mtp.MtpHead(a.checkpoint, tc, norm=norm, model=model, hc8=a.hc == "int8")
        if not int4:
            mtp.engine_format(head)
        V = head.lm_head.shape[0]
        logits = torch.empty(S, K, V, dtype=torch.float32)
        draft = torch.empty(S, K, dtype=torch.int32)
        M = torch.empty(S, hcn * H, dtype=torch.bfloat16)
        for i in range(S):
            # a 2-id sequence: step 1 on (R_i, t_i) at position 0, steps 2 and 3 chained (rows=[0])
            res = mtp.chain(R[i:i + 1].to(tc.dtype), head, [int(toks[i]), int(toks[i])], K, share_sel=True, rows=[0])
            for s in range(K):
                logits[i, s] = res["logits"][s][0].float()
            draft[i] = res["tokens"][0].to(torch.int32)
            M[i] = res["M"][0].to(torch.bfloat16)
        form = (".hc8" if a.hc == "int8" else "") + (".f32" if a.dtype == "fp32" else "")
        path = os.path.join(a.out, f"mtp_{norm}{form}.safetensors")
        save_file({"R": R.contiguous(), "tokens": toks.to(torch.int32).contiguous(), "logits": logits.contiguous(),
                   "draft": draft.contiguous(), "M": M.contiguous()}, path,
                  metadata={"source": "tools/oracle/qwen4exp_mtp_fixture.py", "norm": norm, "dtype": a.dtype,
                            "R": f"from {a.R_from}" if a.R_from else a.R, "hc": a.hc,
                            "selection": "reuse", "experts": "the export's int4" if int4 else "rtn_int4_g64 dequantised"})
        print(f"{path}: {S} samples x {K} steps, drafts {draft.tolist()}")


if __name__ == "__main__":
    main()
