#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Stage `quant` of tools/quantize/quantize_qwen4exp.sh: AutoRound with settings.

    autoround_run.py --model <bf16 snapshot> --out <dir> [--iters 200]
                     [--nsamples 128] [--seqlen 2048] [--batch-size 8] [--grad-accum 1]
                     [--dataset nvidia/OpenCodeInstruct:apply_chat_template]
                     --ple-dir <dir on NVMe> [--bits 4] [--group 64] [--blocks 3,23,44] [--print-only]
                     [--tokenizer-subfolder tokenizer-compat] [--plain-rtn]

Quantised, int4 g64 symmetric, export `auto_round:auto_gptq`: the routed experts (AutoRound unfuses the
original's `mlp.experts.gate_up_proj` / `down_proj` into per-expert linears and exports them per expert),
the shared experts, QSA `q/k/v/o_proj`, GDN `in_proj_qkv` / `in_proj_z` / `out_proj`. Kept bf16: the routers
(`mlp.gate`) and the hyper-connections (AutoRound's own Qwen4 rule), `shared_expert_gate`, GDN `in_proj_a` /
`in_proj_b`, the QSA indexer, the PLE layer (`.ple.`: its table and projections; the table is converted to int8
by ple_int8.py), every norm, the embedding, the vision tower. AutoRound's Qwen4 rule also keeps `shared_expert`
in bf16; ours quantises the shared experts, so that one entry is dropped from
its predefined list here.

`lm_head` is NOT AutoRound's (no `quant_lm_head`): a quantised layer outside the blocks makes it switch low CPU
memory off ("`low_cpu_mem_usage` is not fully supported when there are quantized layers outside blocks"), which
keeps every finished block resident - the whole 360 GB model by the end - and disables the per-block resume. It
would only RTN the head anyway; head_rtn.py packs it afterwards by the engine's rule.

The MTP head (`mtp.*`) is not a transformers module, so it is never tuned: at export AutoRound
(`missing_tensors.py` of the pinned commit) copies the source's `mtp.*` tensors, splits the fused experts per
expert and quantises every linear not in the ignore list by RTN int4 g64. Ours keeps the head's attention and
shared expert bf16 (`loader::q4_mtp_desc`), so those two are in the ignore list; its 512 routed
experts come out int4 g64 per expert, the rest bf16, declared in `extra_config`.

Low CPU memory: the fused-MoE original is built as a meta skeleton and each block materialised from the
checkpoint, tuned, written to the export and freed - except the PLE table, see ple_table_from_file. Calibration: nvidia/OpenCodeInstruct through the checkpoint's chat template (each row a
user turn and the assistant's answer, ending in <|im_end|>; the per-sample BOS/EOS reset is upstream, #2591) -
the model is for agentic coding. The pinned commit is our fork commit whose `calib_dataset.py` reads the
dataset's cached parquet shards (`_load_cached_parquet_dataset`); its fallback is a hub download, which the offline
environment turns into an error. Before AutoRound starts, the cache must hold all of the dataset's
`data/train-*.parquet` shards (OPENCODE_SHARDS), or this refuses - the run can never fall back to pile-10k.

--bits 8: W8A16, every linear named above int8 symmetric at group --group (64; the MTP head's routed experts too, by
the same export rule), the same layers kept bf16; the config says bits 8. On Qwen4-35B-A3B's bf16 weights (RTN,
relative Frobenius error of the dequantised matrix): int8 g64 0.61-0.81 %, g128 0.67-0.96 %, per output channel
0.78-2.56 % (GDN out_proj worst), int4 g64 11-14 % - g64 is the most exact of the three at 1.5 % more bytes than g128,
and its scales are laid out [K/64][N] like the int4 rows'.

--bits 3 / --group 128: the routed experts (`model.language_model.layers.N.mlp.experts.E.{gate,up,down}_proj`) at
that width and group, everything else as above (the dense linears int4 g64, tuned in the same loop). --blocks N,M,..:
only those decoder blocks are tuned and written; every other block is in the ignore list, so AutoRound runs it
forward only (its calibration rows reach the next block in bf16) and its weights are dropped instead of written (a
sample of a few blocks costs their tuning plus one forward of the others, not ~50 min a block).

The dense Qwen4 (`qwen4`) loads through transformers' own Qwen4ForConditionalGeneration (no PLE), every layer's
mlp.gate_proj / up_proj / down_proj quantised like the other dense rows; its MTP head's dense MLP is kept bf16 (ignore
list), as the head's attention; AutoRound's predefined Qwen4 rule `mlp.gate` (the router) would also name
mlp.gate_proj on the dense model and is dropped there.

Qwen4-MoE (`qwen4_moe`, Qwen4-35B-A3B; tools/quantize/quantize_qwen4.sh) runs this same path through transformers' own
Qwen4MoeForConditionalGeneration: its text classes are Qwen4-Exp's line for line (the generated sources differ only
in the class prefix), so AutoRound's vectorised QSA indexer, installed on Qwen4ExpTextQSAIndexer, is put on
Qwen4MoeTextQSAIndexer too once the two forwards are checked to be the same source (moe_indexer_vectorised; without
it the 10 QSA blocks run the per-token loop). Its top-level tokenizer is the checkpoint's own code (tiktoken, and an
import of xgrammar that transformers' remote-code check refuses without it); --tokenizer-subfolder tokenizer-compat
loads the shipped tokenizer.json and chat template instead (tokenizer_from_subfolder): AutoRound renders each
calibration turn as text and tokenizes that text, and on 300 OpenCodeInstruct rows the compat template's text and
ids equal the checkpoint's own encoder's (and Qwen3.8's tokenizer.json ids). --plain-rtn: round to nearest, int4
g64, no calibration data and no activation statistics (iters 0, disable_opt_rtn) - the fast first export.

Resumable through AutoRound's per-block checkpoint
(`AR_RESUME_DIR`, set by the script): a rerun with the same settings skips the blocks already written.
"""
import argparse
import glob
import json
import os
import resource
import shutil
import time

OPENCODE = "nvidia/OpenCodeInstruct"
OPENCODE_SHARDS = 50
IGNORE = ["shared_expert_gate", "in_proj_a", "in_proj_b", "indexer", ".ple.", "mtp.layers.0.self_attn",
          "mtp.layers.0.mlp.shared_expert"]


EXPERTS = r"^model\.language_model\.layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)_proj$"
BLOCK = "model.language_model.layers.{}."
DENSE_IGNORE = ["mtp.layers.0.mlp"]   # the dense head's MLP stays bf16
DENSE_ROWS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def is_dense(raw: dict) -> bool:
    """The dense Qwen4 (model_type qwen4 / qwen4_text): no experts, a SwiGLU MLP a layer."""
    return (raw.get("model_type") or raw.get("text_config", {}).get("model_type")) in ("qwen4", "qwen4_text")


def settings(a, dense: bool = False) -> dict:
    ignore = IGNORE + (DENSE_IGNORE if dense else []) + \
        ([BLOCK.format(n) for n in range(a.num_layers) if n not in a.blocks] if a.blocks else [])
    extra = {}
    if a.bits != 8 and (a.bits, a.group) != (4, 64):
        extra["layer_config"] = {EXPERTS: {"bits": a.bits, "group_size": a.group, "sym": True}}
    return extra | {
        "scheme": "W8A16" if a.bits == 8 else "W4A16", "group_size": a.group if a.bits == 8 else 64,
        "sym": True,
        "iters": a.iters, "nsamples": a.nsamples, "seqlen": a.seqlen, "batch_size": a.batch_size,
        "gradient_accumulate_steps": a.grad_accum,
        "dataset": a.dataset, "low_gpu_mem_usage": True, "low_cpu_mem_usage": True, "device_map": "xpu",
        "ignore_layers": ",".join(ignore), "seed": a.seed, "disable_model_free": True,
    } | ({"iters": 0, "disable_opt_rtn": True} if a.plain_rtn else {}) | \
        ({"enable_torch_compile": False} if a.no_torch_compile else {})


def drop_shared_expert_rule(dense: bool = False) -> None:
    """AutoRound's predefined Qwen4 ignore list keeps `shared_expert` in bf16; ours quantises it. A dense model also
    drops every rule that would match one of its MLP rows (the router's `mlp.gate` names mlp.gate_proj too)."""
    import auto_round.compressors.base as base
    orig = base.get_predefined_ignore_layers

    def ours(model):
        return [n for n in orig(model)
                if n != "shared_expert" and not (dense and any(n in row for row in DENSE_ROWS))]
    base.get_predefined_ignore_layers = ours


def ple_table_from_file(ple_dir: str) -> None:
    """The 95.4 GiB PLE table as a file-backed (mmap) tensor instead of AutoRound's in-memory concatenation.

    At the pinned commit, materialising layer 1 reads the 128 `ngram_embedding.shard_*` tensors and
    `torch.cat`s them (`disk_stream_util._assemble_sharded_tensor`): ~190 GiB at the peak on a 121 GiB machine. Here
    the shards are streamed once into one raw bf16 file in `ple_dir` (reused on a resume) and the table is
    `torch.from_file` of it: pages are read when a lookup touches them and the kernel may drop them again, so only
    the rows the calibration tokens hit stay resident. The file must be on a fast disk (NVMe): the first lookups
    are millions of small random reads. The values are the shards' bytes in order - the `bf16` stage checks the
    exported table bitwise against the source."""
    import torch
    import auto_round.utils.disk_stream_util as ds
    orig = ds._assemble_sharded_tensor

    def ours(index, full_name, device):
        if not full_name.endswith("ngram_embedding.weight"):
            return orig(index, full_name, device)
        prefix = full_name[: -len("weight")] + "shard_"
        names = sorted((n for n in index.weight_map if n.startswith(prefix) and n.endswith(".weight")),
                       key=lambda n: int(n[len(prefix):-len(".weight")]))
        path = os.path.join(ple_dir, full_name + ".bf16")
        meta_path = path + ".json"
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                rows, dim = json.load(f)["shape"]
        else:
            os.makedirs(ple_dir, exist_ok=True)
            rows, dim = 0, None
            with open(path + ".tmp", "wb") as f:
                for n in names:
                    t = index.read_tensors([n], device="cpu")[n]
                    assert t.dtype == torch.bfloat16, f"{n} is {t.dtype}"
                    rows, dim = rows + t.shape[0], t.shape[1]
                    t.contiguous().view(torch.int16).numpy().tofile(f)
                    del t
            os.replace(path + ".tmp", path)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"shape": [rows, dim], "shards": len(names)}, f)
        print(f"PLE table {full_name}: {len(names)} shards -> {path} [{rows}][{dim}] bf16, file-backed", flush=True)
        return torch.from_file(path, shared=False, size=rows * dim, dtype=torch.bfloat16).view(rows, dim), "cpu"
    ds._assemble_sharded_tensor = ours


def moe_indexer_vectorised() -> None:
    """AutoRound's vectorised QSA indexer on Qwen4MoeTextQSAIndexer as on Qwen4ExpTextQSAIndexer - refused unless
    the two classes' sources are the same up to the class prefix."""
    import inspect
    import re
    from auto_round.modeling.qwen4_exp_qsa import patch_qwen4_exp_indexer
    from transformers.models.qwen4_exp import modeling_qwen4_exp as E
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    def src(o):
        return re.sub(r"Qwen4(Exp|Moe)", "Qwen4X", inspect.getsource(o))
    for n in ("TextQSAIndexer", "TextAttention", "TextDecoderLayer"):
        if src(getattr(E, "Qwen4Exp" + n)) != src(getattr(M, "Qwen4Moe" + n)):
            raise SystemExit(f"Qwen4Moe{n} is not Qwen4Exp{n}'s source: the vectorised indexer is not checked for it")
    if src(E.apply_rotary_pos_emb) != src(M.apply_rotary_pos_emb):
        raise SystemExit("qwen4_moe's apply_rotary_pos_emb differs from qwen4_exp's")
    if "block_topk" not in inspect.getsource(E.Qwen4ExpTextQSAIndexer.__init__):
        # transformers 5.26's indexer (a token budget over compressed groups with a carried tail, M-RoPE) is not
        # the one AutoRound's vectorised forward reads (block_topk): it stopped at the first QSA layer. The
        # transformers forward runs instead.
        print("QSA indexer: transformers' own forward (AutoRound's vectorised one targets an older indexer)",
              flush=True)
        return
    if not patch_qwen4_exp_indexer():
        raise SystemExit("AutoRound's vectorised QSA indexer did not install (AR_DISABLE_QWEN4_QSA_VECTORIZE set?)")
    M.Qwen4MoeTextQSAIndexer.forward = E.Qwen4ExpTextQSAIndexer.forward
    print("QSA indexer: AutoRound's vectorised forward on Qwen4MoeTextQSAIndexer", flush=True)


def tokenizer_from_subfolder(model: str, sub: str) -> None:
    """Every AutoTokenizer load of the model directory reads its `sub` folder (AutoRound loads the tokenizer itself
    while building the model; a tokenizer passed in is replaced on that path)."""
    from transformers import AutoTokenizer
    orig = AutoTokenizer.from_pretrained.__func__
    root = os.path.realpath(model)

    def ours(cls, name, *args, **kw):
        if isinstance(name, str) and os.path.realpath(name) == root and "subfolder" not in kw:
            kw["subfolder"] = sub
        return orig(cls, name, *args, **kw)
    AutoTokenizer.from_pretrained = classmethod(ours)


def processor_builtin(model: str, sub: str) -> None:
    """The released checkpoint names its own processor code (processing_qwen4.Qwen4VLProcessor, auto_map) and
    AutoRound takes it for a multimodal model, whose calibration needs a processor: without trust_remote_code the
    load fails and the run stops at "processor should not be None". transformers' own processor for qwen4_moe
    (Qwen3VLProcessor) over the `sub` tokenizer and the checkpoint's image settings stands in; the calibration text
    goes through the tokenizer either way."""
    from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    orig = AutoProcessor.from_pretrained.__func__
    root = os.path.realpath(model)

    def ours(cls, name, *args, **kw):
        if not (isinstance(name, str) and os.path.realpath(name) == root):
            return orig(cls, name, *args, **kw)
        tok = AutoTokenizer.from_pretrained(name, subfolder=sub)
        return Qwen3VLProcessor(image_processor=AutoImageProcessor.from_pretrained(name), tokenizer=tok,
                                video_processor=Qwen3VLVideoProcessor(), chat_template=tok.chat_template)
    AutoProcessor.from_pretrained = classmethod(ours)


def write_only_blocks(blocks: list[int]) -> None:
    """--blocks: a block outside the sample is dropped (to meta) instead of written - it was only run forward."""
    import re
    from auto_round.compressors.shard_writer import ShardWriter
    orig = ShardWriter.save_module

    def ours(self, m, name=None):
        prefix = name if name is not None else getattr(m, "global_name", "model")
        hit = re.fullmatch(r"model\.language_model\.layers\.(\d+)", prefix)
        if hit and int(hit.group(1)) not in blocks:
            m.to("meta")
            return None
        return orig(self, m, name)
    ShardWriter.save_module = ours


def require_opencode() -> None:
    """The cached OpenCodeInstruct parquet shards, all of them, or exit (no silent fallback)."""
    from huggingface_hub import snapshot_download
    try:
        snap = snapshot_download(OPENCODE, repo_type="dataset", local_files_only=True)
    except Exception as e:  # noqa: BLE001 - the hub's errors for a missing cache entry vary
        raise SystemExit(f"calibration data: {OPENCODE} is not in the HF cache ({e}) - refusing to run")
    shards = sorted(glob.glob(os.path.join(snap, "data", "train-*.parquet")))
    if len(shards) != OPENCODE_SHARDS:
        raise SystemExit(f"calibration data: {snap} has {len(shards)} of {OPENCODE_SHARDS} train parquet shards")
    print(f"calibration data: {OPENCODE} from {snap} ({len(shards)} parquet shards)", flush=True)


def autoround_info() -> dict:
    import auto_round
    return {"version": auto_round.__version__, "path": os.path.dirname(auto_round.__file__),
            "commit": os.environ.get("AR_COMMIT", "?"), "patched": os.environ.get("AR_PATCH", "?"),
            "base": os.environ.get("AR_BASE", "?"), "ref": os.environ.get("AR_REF", "?")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1, help="micro-batches a tuning step sums; batch-size x grad-accum is the step's batch")
    ap.add_argument("--dataset", default=OPENCODE + ":apply_chat_template")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ple-dir", required=True, help="where the PLE table's raw bf16 file goes (fast disk, ~102 GB)")
    ap.add_argument("--bits", type=int, default=4, choices=[3, 4, 8],
                    help="the routed experts' width (3: int3), or 8: every quantised linear int8 (W8A16)")
    ap.add_argument("--group", type=int, default=64, choices=[64, 128],
                    help="the routed experts' group (--bits 8: every linear's)")
    ap.add_argument("--blocks", default="", help="comma list of decoder blocks to tune and write (default: all)")
    ap.add_argument("--tokenizer-subfolder", default="", help="load the tokenizer from this folder of the model")
    ap.add_argument("--plain-rtn", action="store_true", help="round to nearest, no calibration (iters 0)")
    ap.add_argument("--no-torch-compile", action="store_true", help="tune without torch.compile")
    ap.add_argument("--print-only", action="store_true")
    a = ap.parse_args()
    with open(os.path.join(a.model, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    a.num_layers = raw.get("text_config", raw)["num_hidden_layers"]
    a.blocks = sorted(int(b) for b in a.blocks.split(",") if b)
    dense = is_dense(raw)
    kw = settings(a, dense)
    call = f"AutoRound({a.model!r}, " + ", ".join(f"{k}={v!r}" for k, v in kw.items()) + \
        f").quantize_and_save({a.out!r}, format='auto_round:auto_gptq')"
    print(call, flush=True)
    if a.print_only:
        return
    if a.dataset.split(":")[0] in (OPENCODE, "opencode-instruct") and not a.plain_rtn:
        require_opencode()
    import torch
    from auto_round import AutoRound
    drop_shared_expert_rule(dense)
    if raw.get("model_type") == "qwen4_moe":
        moe_indexer_vectorised()
    if a.tokenizer_subfolder:
        tokenizer_from_subfolder(a.model, a.tokenizer_subfolder)
        if os.path.exists(os.path.join(a.model, "processor_config.json")):
            processor_builtin(a.model, a.tokenizer_subfolder)
    ple_table_from_file(a.ple_dir)
    if a.blocks:
        write_only_blocks(a.blocks)
    t0 = time.time()
    ar = AutoRound(a.model, **kw)
    ar.quantize_and_save(a.out, format="auto_round:auto_gptq")
    export = os.path.dirname(min(glob.glob(os.path.join(a.out, "**", "config.json"), recursive=True), key=len))
    # AutoRound writes a generation_config.json made from config.json (eos 248044 only, no sampling defaults): the
    # served model then never stops at <|im_end|>. The original's file replaces it.
    shutil.copyfile(os.path.join(a.model, "generation_config.json"), os.path.join(export, "generation_config.json"))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    recipe = {"autoround": autoround_info(), "call": call, "settings": kw,
              "ignore_layers_ours": IGNORE + (DENSE_IGNORE if dense else []), "dense": dense,
              "experts": {"bits": a.bits, "group_size": a.group}, "blocks": a.blocks or "all", "plain_rtn": a.plain_rtn,
              "source": os.path.abspath(a.model), "torch": torch.__version__, "seconds": round(time.time() - t0),
              "peak_rss_gib": round(peak, 1), "made": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}
    with open(os.path.join(export, "qwen4exp_recipe.json"), "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=1)
    print(f"exported to {export} in {recipe['seconds']} s, peak RSS {peak:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
