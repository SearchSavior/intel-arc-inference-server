#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Every input of tools/quantize/quantize_qwen4.sh checked, nothing quantised (its `dry-run`).

    dry_run_qwen4.py <snapshot> [--nsamples 128] [--seqlen 2048] [--calib]

  config     architectures Qwen4MoeForConditionalGeneration, model_type qwen4_moe; the widths printed
  weights    model.safetensors.index.json: every shard it names is present, each shard's size is what its own
             header says (8 + header + the last tensor's end: a cut-off download fails), every tensor the index
             names is in its shard's header (headers only, no tensor read)
  ple        the n-gram (PLE) table the `ple` stage converts: every one of its split_ngram_parts shards in the
             index, its three I64 tensors equal the formula, the shards cover the heads' rows; its bf16 and int8
             sizes printed (ple_int8.py's checks, before any row is read)
  classes    transformers has Qwen4MoeForConditionalGeneration; its text classes are Qwen4-Exp's (the vectorised
             QSA indexer, autoround_run.moe_indexer_vectorised)
  tokenizer  the run's tokenizer, the checkpoint's tokenizer-compat/ (autoround_run.py --tokenizer-subfolder): its
             ids on code, prose, CJK and a tool call inside the 248320-row embedding, EOS <|im_end|>, a user +
             assistant turn rendered by its chat template ends in <|im_end|>
  data       every nvidia/OpenCodeInstruct parquet shard in the HF cache (autoround_run.require_opencode);
             --calib: AutoRound's own loader packs nsamples x seqlen rows with this tokenizer (the run's
             calibration set; reads the 6.4 GB parquet, about a minute of CPU)

Prints one line a check and "DRY RUN: OK" (exit 0), or "DRY RUN: FAIL" with every failed check (exit 1).
"""
import argparse
import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SAMPLES = [
    "def merge(a: list[int], b: list[int]) -> list[int]:\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n",
    "The quick brown fox jumps over the lazy dog; résumé, naïve, 1234567890.",
    "量子化されたモデルは同じ語彙を使います。模型量化后词表不变。",
    '<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.cc\n</parameter>\n</function>\n</tool_call>',
]


def check_config(snap: str) -> str:
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        c = json.load(f)
    if c.get("architectures") != ["Qwen4MoeForConditionalGeneration"] or c.get("model_type") != "qwen4_moe":
        raise ValueError(f"architectures {c.get('architectures')} model_type {c.get('model_type')}: not Qwen4-MoE")
    t = c["text_config"]
    return (f"hidden {t['hidden_size']}, {t['num_hidden_layers']} layers ({t['layer_types'].count('full_attention')} "
            f"QSA), {t['num_experts']} experts top {t['num_experts_per_tok']} x {t['moe_intermediate_size']}, shared "
            f"{t['shared_expert_intermediate_size']}, PLE layers {t.get('ple_layer_ids')} ({t.get('split_ngram_parts')}"
            f" shards), MTP {t.get('mtp_num_hidden_layers')}, vocab {t['vocab_size']}, transformers "
            f"{c.get('transformers_version')}")


def check_weights(snap: str) -> str:
    with open(os.path.join(snap, "model.safetensors.index.json"), encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    files = sorted(set(wm.values()))
    errs, total = [], 0
    for fn in files:
        p = os.path.join(snap, fn)
        if not os.path.exists(p):
            errs.append(f"{fn} missing")
            continue
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        want = 8 + n + max((e["data_offsets"][1] for e in h.values()), default=0)
        size = os.path.getsize(p)
        total += size
        if size != want:
            errs.append(f"{fn}: {size} bytes, its header says {want}")
        errs += [f"{k} not in {fn}" for k, v in wm.items() if v == fn and k not in h][:3]
    if errs:
        raise ValueError(f"{len(errs)} problems: " + "; ".join(errs[:8]))
    return f"{len(files)} shards, {len(wm)} tensors, {total / 1e9:.1f} GB, every size matches its header"


def check_ple(snap: str) -> str:
    import ple_int8 as PI
    t, base, shards, tm = PI.ple_source(snap)
    _, sizes, _ = PI.check_constants(t, base, tm)
    rows_per, dim = tm[shards[0]][1]["shape"]
    if rows_per * len(shards) < sum(sizes):
        raise ValueError(f"{len(shards)} shards x {rows_per} rows < the heads' {sum(sizes)} rows")
    return (f"{len(shards)} bf16 shards [{rows_per}][{dim}] = {rows_per * len(shards) * dim * 2 / 1e9:.2f} GB, "
            f"{len(sizes)} heads, {sum(sizes)} rows -> int8 {sum(sizes) * dim / 1e9:.2f} GB + bf16 scales "
            f"{sum(sizes) * 2 / 1e9:.2f} GB")


def check_classes() -> str:
    import transformers
    from transformers import Qwen4MoeForConditionalGeneration  # noqa: F401
    import inspect
    import re
    from transformers.models.qwen4_exp import modeling_qwen4_exp as E
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    same = [n for n in ("TextQSAIndexer", "TextAttention", "TextDecoderLayer", "TextSparseMoeBlock", "TextPLELayer")
            if re.sub(r"Qwen4(Exp|Moe)", "Qwen4X", inspect.getsource(getattr(E, "Qwen4Exp" + n))) ==
            re.sub(r"Qwen4(Exp|Moe)", "Qwen4X", inspect.getsource(getattr(M, "Qwen4Moe" + n)))]
    if len(same) != 5:
        raise ValueError(f"only {same} of the Qwen4-MoE text classes are Qwen4-Exp's source")
    return f"transformers {transformers.__version__}: Qwen4MoeForConditionalGeneration, text classes = Qwen4-Exp's"


def load_tokenizer(snap: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snap, subfolder="tokenizer-compat")


def check_tokenizer(snap: str, tok) -> str:
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        vocab = json.load(f)["text_config"]["vocab_size"]
    for s in SAMPLES:
        ids = tok.encode(s, add_special_tokens=False)
        if not ids or max(ids) >= vocab:
            raise ValueError(f"{s[:30]!r} -> {ids[:12]}: an id outside the {vocab}-row embedding")
    if tok.eos_token != "<|im_end|>":
        raise ValueError(f"EOS {tok.eos_token!r}, expected <|im_end|>")
    text = tok.apply_chat_template([{"role": "user", "content": "Write a sort."},
                                    {"role": "assistant", "content": "def sort(x):\n    return sorted(x)"}],
                                   tokenize=False, add_generation_prompt=False)
    ids = tok(text)["input_ids"]
    if tok.eos_token_id not in ids[-2:]:
        raise ValueError(f"a rendered turn ends in {ids[-3:]}, not <|im_end|> ({tok.eos_token_id})")
    return (f"tokenizer-compat ({type(tok).__name__}, {len(tok)} tokens), {len(SAMPLES)} samples inside the {vocab}-row "
            f"embedding, a rendered turn ends in <|im_end|> = {tok.eos_token_id}")


def check_calib(tok, nsamples: int, seqlen: int) -> str:
    from auto_round.calib_dataset import get_opencode_instruct_dataset
    t0 = time.time()
    ds = get_opencode_instruct_dataset(tok, seqlen, apply_chat_template=True, seed=42, nsamples=nsamples)
    rows = len(ds)
    lens = {len(r["input_ids"]) for r in ds}
    if rows < nsamples or lens != {seqlen}:
        raise ValueError(f"{rows} rows of lengths {sorted(lens)[:4]}, the run needs {nsamples} x {seqlen}")
    return (f"AutoRound's OpenCodeInstruct loader: {rows} packed rows x {seqlen} tokens "
            f"(the run takes {nsamples}), {time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot")
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--calib", action="store_true")
    a = ap.parse_args()
    fails, tok = [], None

    def step(name, fn, *args):
        try:
            print(f"  {name:9s} ok: {fn(*args)}", flush=True)
            return True
        except (Exception, SystemExit) as e:  # noqa: BLE001 - every failure is reported, the others still run
            fails.append(name)
            print(f"  {name:9s} FAIL: {e}", flush=True)
            return False

    step("config", check_config, a.snapshot)
    if step("weights", check_weights, a.snapshot):
        step("ple", check_ple, a.snapshot)
    step("classes", check_classes)
    try:
        tok = load_tokenizer(a.snapshot)
    except Exception as e:  # noqa: BLE001
        fails.append("tokenizer")
        print(f"  tokenizer FAIL: {e}", flush=True)
    if tok is not None:
        step("tokenizer", check_tokenizer, a.snapshot, tok)
    import autoround_run
    step("data", lambda: autoround_run.require_opencode() or "every parquet shard cached")
    if a.calib and tok is not None:
        step("calib", check_calib, tok, a.nsamples, a.seqlen)
    if fails:
        print(f"DRY RUN: FAIL ({', '.join(fails)})")
        sys.exit(1)
    print("DRY RUN: OK")


if __name__ == "__main__":
    main()
