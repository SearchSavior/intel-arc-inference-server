# Muse Glimmer 1.5: handoff to the next agent

Written to you, the agent taking over. Read `CLAUDE.md` first; its rules win over anything here. Branch
`claude/epic-einstein-q1y4i4`, worktree `.claude/worktrees/epic-einstein-q1y4i4`; nothing is pushed (the user's rule
on this machine: commit unsigned on the worktree branch, never push).

## The goal

Serve Meta's Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-INT4`, `model_type` `muse_glimmer`) on Intel Arc
Pro B70 cards, text only first, reproducing the release's trained numeric recipe (the `qat` recipe of
`tools/oracle/muse_ref.py`: int4 g256 weights with fractional zero points, per-token int8 activations, 4-bit K/V on
the 13 global layers). The model's facts and every rounding point are in `src/model/muse15.h`, `src/common/fq4.h` and
the docstring of `tools/oracle/muse_ref.py`.

## Where it stands

The whole model runs on one card, decode and prompt pass, and matches the reference.

| | measured on GPU 1 |
|---|---|
| decode, position 43 | 31.24 ms a token (32.0 t/s) |
| decode, 256 tokens after a 3,240-id prompt | 32.50 ms a token |
| prompt pass, 2,048 / 3,240 / 8,000 ids | 1,752 / 1,743 / 1,657 ids a second |
| weights on the card | 13.67 GB (the linears; the embedding rides in the release's packed form) |
| prose prompt, stepped decode | the 8 greedy ids of this machine's bf16 golden: 4719 79192 290 76693 1808 4651 26 589 |

The decode floor at the card's 590 GB/s through a Level Zero launch (docs/01-hardware.md) is 13.67 GB / 590 GB/s =
23.2 ms a token; decode is at 74 % of it.

**The reference is CPU dependent.** The handoff before this one listed `589 13587 ...` (" The town had learned to
live", perplexity 12.07) from a 4-core AVX2 machine. On this 20-core AVX-512 machine the same command gives perplexity
12.87 and `4719 79192 ...` (" By noon the tide would turn. The"): the bf16 GEMMs sum in another order and the first
decision is close (4719 at 17.84, 589 at 17.40). Judge against a golden made on the same machine, with the f32 judge
(`--mode f32 --force <ids>`) for close rows; `tools/oracle/README.md` records it. The prompt pass takes 341 at row 6 of
the prose prompt where the stepped decode and the golden take 26: a three-way near-tie (golden 1574 and 26 tied at
18.068, 341 at 17.995; the f32 judge 1574 18.033, 341 18.017, 26 17.930).

### What is built (commits on the branch, oldest first)

- `src/loader/muse15_{layout.h,repack.h,repack.cc}`: the release's packed tensors into the card's layout - the codes
  as `u32 [K/8][N]` (gemv.cl's layout-0 order), the release's f16 scale and offset `[K/256][N]`; the embedding kept in
  the release's row form; norms fp32 (`bf16(1 + w)` for the centred gains); the fp32 RoPE table
  (`muse_rope_table`, cos/sin NOT rounded: the qat recipe rotates in fp32). `tests/loader/muse15_repack_test.cc`.
- `src/kernels/gemv.cl` `GEMV_FQ4`: the decode GEMV makes each weight `bf16((q + o) * s)` in registers (the trained
  bf16 weight exactly) with the hardware fp32 -> bf16 convert, activations broadcast (`GEMV_XBCAST`). Built for Muse's
  five shapes at S 1/2/4/8 (`gemv_fq4_M1_K*_N*_S*`). `tests/kernels/muse_gemv_test.cc` checks against a double
  reference and times every build.
- `src/kernels/muse/muse_prep.cl`: every step between the linears, rounding where the reference rounds: the embedding
  and its weightless norm; centred norm + int8 activation; q|k|v|g's head norms, query scale 3.87, RoPE or the global
  layers' 4-bit K/V round trip, the cache write; the gate (`rne(rne(sigmoid(g)) * o)`) + int8; post norm + residual +
  next norm + int8; SwiGLU + int8 (one work-group a row for the prompt pass; `muse_swiglu_h` + `muse_quant_row` over
  78 work-groups for decode); the soft-capped head; `muse_dequant` (bf16 weights for the prompt pass's GEMM).
  `tests/kernels/muse_prep_test.cc`: bit for bit against the host's chain wherever there is no transcendental.
- `src/kernels/muse/muse_attn.cl` (decode) and `muse_pf_attn.cl` (prompt pass): Muse's own attention (started from
  Kolibri's sources with every other model's options stripped; the user asked for Muse's own kernels). Sliding: the
  2048-key window including the query, over an 8192-row ring; global: over the cache. `tests/kernels/muse_attn_test.cc`.
- `src/runtime/muse/muse_engine.{h,cc}` (`b70_muse_runtime`): load, one captured decode list (`step`, `generate`),
  `prefill` in 4096-row chunks (dequant -> `pf_gemm_T0` -> prep -> flash attention), `profile_step` and a prefill
  profile (device time by kernel family), residual taps against the golden.
- `tests/runtime/muse_decode_test.cc`: the whole model. `muse_decode_test <snapshot> <ids> [gen] [expected ids]`;
  `MUSE_STEPPED=1` (prompt through decode steps), `MUSE_GOLDEN=<golden.safetensors>` (per-layer residual comparison),
  `MUSE_PROFILE=1` (prefill and decode profiles).

The global layers' cache holds the 4-bit round-tripped K/V as **bf16** (1024 B a position, not the spec's 320 B):
right values, 3.2x the memory. Fine to 8k; packed storage is needed before long contexts (below).

## Profiles (where the time goes now)

Decode, one step at position ~3,500 (device time; the profiled step runs ~1 ms slower than an unprofiled one):

| family | ms |
|---|---|
| GEMV gate\|up | 13.13 |
| GEMV down | 7.19 |
| GEMV q\|k\|v\|g | 3.36 |
| post-add + norm (2 a layer, one work-group each) | 2.93 |
| attention sliding / global / reduce | 1.54 / 0.93 / 0.45 |
| GEMV o_proj | 1.59 |
| GEMV lm_head | 1.26 |
| SwiGLU, gate, attn prep | 0.55, 0.35, 0.27 |
| sum | 33.59 |

Prompt pass, 8,000 ids (4,796 ms device): GEMMs 3,244 (~140 TFLOP/s, 76 % of the 183.45 peak), attention 606 (sliding
351, global 254; ~30 TFLOP/s), weight dequant 385, SwiGLU 304, post-adds 151, attn prep 74.

No Muse binary spills registers (each recompiled alone; ocloc prints a spill warning, `tools/probe/pfa_spill.sh`'s
check).

## Measured and not kept

- Weight forms: a bf16 table of each group's 16 weights (the exact values, but 155 GB/s: one token's linears 108 ms);
  s4 codes with an fp32 `(o + 8) * s` bias (int8 x s4 DPAS-ready, fastest at the time, but not the trained weights -
  on the prose prompt its 4th id left the f32 judge's top two). Both removed; `loader/muse15_layout.h` records them.
- `muse_dequant` four columns a work-item: 211 ms against 192 a 2048-row chunk.
- `pf_gemm_T0_R` (N-fastest work-group order): slower at 2048- and 4096-row chunks (1,613 against 1,654 ids/s).

## Next, in order (performance first: the user's priority)

1. **Decode post-add** (2.93 ms, one 512-wide work-group reading S x 6656 fp32 partials twice a layer): spread it
   over work-groups as SwiGLU was (`muse_swiglu_h` / `muse_quant_row`); it needs three row-wide reductions (the two
   norms' sums of squares, the activation's amax), so phases or a smaller split-K on o_proj / down. Keep the host
   chain in `muse_prep_test` in the kernel's sum order.
2. **Decode attention at depth** (2.9 ms at 3.5k, grows with the global cache): the reduce is 0.45 ms for 52 launches;
   fuse it with `muse_gate_q`, and look at the sliding decode's 34 blocks x 2 KV heads (68 work-groups) occupancy.
3. **Decode GEMVs** (26.5 ms, ~520 GB/s now): still ALU bound - per weight a shift, mask, int->float, add, mul,
   convert, shift, fma. Ideas not yet measured: `GEMV_AHEAD` / `GEMV_BLOCK2D` (the 2D weight read) for the FQ4 builds,
   two columns a lane sharing the activation broadcasts.
4. **Prompt pass**: attention at ~30 TFLOP/s (GQA 16 - a sub-group's 8 rows are one q head, so K/V tiles are re-read
   per head; fold heads into the DPAS rows), SwiGLU into the gate|up GEMM's epilogue, the dequant pass (385 ms at 8k)
   into the GEMM.
5. **Packed 4-bit global K/V** (320 B a position: codes + f16 scale and offset per 32, K's groups interleaved -
   `common/fq4.h`), read by both attentions; needed for long contexts.
6. **Serving.** Not started in the server: `b70-serve` dispatch for `muse_glimmer`, an `EngineIface` adapter
   (`prefill` -> the first id pending; `step` returns it and decodes the next; sampled requests draw from
   `MuseEngine::logits()`), the chat format and output parser, template tests (`tests/tokenizer/inkling2*`'s way),
   the README row, `docs/03-models.md` and `docs/17-running-models.md`. Facts gathered: the template is harmony-like -
   the prompt ends `<|start|>assistant`, the model writes ` to=self<|message|>REASONING<|eom|>` then
   `<|start|>assistant to=user<|message|>ANSWER<|eot|>`; tool calls `to=NAME` with an `<atem:function_calls>` XML
   body; `reasoning_effort` low | medium | high | xhigh (default xhigh); EOS 200001 `<|end_of_text|>` and 200008
   `<|eot|>` (`<|eom|>` 200007 is not one); `generation_config.json` T 1.0, top-p 0.95, top-k 64. An untracked draft
   parser is in the worktree (`src/server/toolcall_muse.{h,cc}`, not wired, not built, not tested) - use or discard.
7. The planner and the plan test across `--prefill-backend` / `--kv-cache` / one card vs `tp` (CLAUDE.md's rule), and
   `tp` / `pp` if the model goes on two cards.

## Running things on this machine

- No GCC 16 on the host. Build in the local docker image `b70-buildenv:host` (GCC 16.2, ocloc, the Level Zero GPU
  runtime, libssl / libwebp, unifdef), the worktree mounted at its own path, the host's rustup mounted (without cargo
  the configure fails on the cli tests):

  ```sh
  W=$PWD; docker run --rm -u $(id -u):$(id -g) -v $W:$W -w $W -e HOME=/home/echo \
    -v /home/echo/.cargo:/home/echo/.cargo -v /home/echo/.rustup:/home/echo/.rustup \
    -e PATH=/home/echo/.cargo/bin:/usr/local/bin:/usr/bin:/bin b70-buildenv:host \
    sh -c 'cmake --build build-dev --target muse_decode_test -j16'
  ```

  `build-host/` is the host-only build (`-DB70_DEVICE_KERNELS=OFF`, `ctest -L host`: 263 pass), `build-dev/` the
  device build. Both are untracked.
- GPU runs: GPU 1 only (`ZE_AFFINITY_MASK=1`; GPU 0 is in use), add `--device /dev/dri --group-add $(stat -c %g
  /dev/dri/renderD128)`, and for the checkpoint `-v /home/echo/.cache/huggingface:/home/echo/.cache/huggingface:ro`.
  Snapshot: `~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-INT4/snapshots/a40eef960bfbb0afd41ced4ba1fc168f46d968bf`.
- Prompts: `~/venvs/ovgenai-verify/bin/python -P tools/oracle/tokenize.py <snapshot> encode --bos <text>` (the prose
  prompt is 43 ids, `tests/golden/prompts/long.txt` 3,240).
- The CPU reference: a venv from `tools/oracle/muse_requirements.txt` (torch 2.16 CPU first); `muse_ref.py run` over
  the prose prompt and 8 ids takes ~630 s here, peak RSS 18 GiB. The goldens, ids and venv of this session were in the
  session scratchpad and are gone; regenerate them.

## Rules that bit this work

- CLAUDE.md: no internal plan or task codes in any text; one targeted check per change; every number measured.
- `loader::SafetensorsSet` joins the directory and file names without a separator: pass the directory with a
  trailing `/`.
- Muse's kernels set `#pragma OPENCL FP_CONTRACT OFF` and rely on the build's `-cl-fp32-correctly-rounded-divide-sqrt`;
  `sigm` is an OpenCL built-in name (use another).
- `kol_*` sources are Kolibri's; the user wants Muse on its own kernels (`src/kernels/muse/`). The shared engine
  kernels (`gemv.cl`, `pf_gemm.cl`, `argmax.cl`) are shared on purpose; a change there is a define and is carried to
  the other models where it applies.
