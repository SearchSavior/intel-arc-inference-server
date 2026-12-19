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
| cold weight load (52 layers + lm_head + embed, 14.37 GB) | 6.79 s (2.01 GB/s linears, 2.57 GB/s O_DIRECT disk floor) |
| decode, position 43 | 27.33 ms a token (36.6 t/s) |
| decode, positions 3,240 / 8,000 / 16,384 / 32,768 / 65,536 | 29.18 / 29.16 / 29.75 / 30.70 / 32.42 ms a token |
| prompt pass, 43 / 3,240 / 8,000 / 16,384 / 32,768 / 65,536 ids | 633.3 (68 ms) / 1,819.0 / 1,734.2 / 1,648.1 / 1,465.3 / 1,211.1 ids a second |
| weights on the card | 13.67 GB (the linears; the embedding rides in the release's packed form) |
| global K/V cache | 320 B a position per global layer (4,160 B/pos across 13 layers; 545 MB at 128k) |
| prose prompt (43 ids), greedy ids | 4719 79192 290 76693 1808 4651 1574 57 (row 6 is the f32 judge's #1 in the 1574 / 341 / 26 tie) |

The decode floor at the card's 590 GB/s through a Level Zero launch (docs/01-hardware.md) is 13.67 GB / 590 GB/s =
23.2 ms a token; decode is at 85 % of it at pos 43 (80 % at pos 8,000), with decode GEMVs at 538–573 GB/s (91–97 % of
the floor).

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
  bf16 weight exactly) with the hardware fp32 -> bf16 convert, `GEMV_BLOCK2D=8`, `GEMV_AHEAD=2/4`, and `GEMV_NCOL=2`
  (two 16-col tiles per sub-group on `gate|up` and `lm_head`, sharing activation broadcasts). Built for Muse's five
  shapes (`gemv_fq4_*` and `gemv_fq4_nc2_*`, running at 538–573 GB/s). `tests/kernels/muse_gemv_test.cc`.
- `src/kernels/muse/muse_prep.cl`: every step between the linears, rounding where the reference rounds: the embedding
  and its weightless norm; centred norm + int8 activation; q|k|v|g's head norms, query scale 3.87, bf16 Q, RoPE + bf16
  ring on sliding layers or packed 4-bit K/V (`kc`/`vc` u32 + `kv_so` f16 `{s, o}`, 320 B/pos) on global layers;
  one-time 65536-entry device LUTs (`muse_silu_table`, `muse_sig_table`) for prefill SwiGLU (`muse_swiglu_q_tab`) and
  gate (`muse_gate_q_tab`); 3-phase 26-WG decode post-add + norm (`muse_post_a`, `muse_post_h`, `muse_post_norm_q`);
  78-WG decode SwiGLU (`muse_swiglu_h` + `muse_quant_row`); hybrid SLM + SIMD32 pairwise `wg_sum`; soft-capped head;
  `muse_dequant`. `tests/kernels/muse_prep_test.cc`.
- `src/kernels/muse/muse_pf_gemm.cl`: direct on-the-fly FQ4 prefill GEMM (`muse_pf_gemm_fq4_A8_B1_S4`, `NA=8 NB=1 SN=4
  PFD=2`, 256 GRF, zero spills, bit-identical to `muse_dequant + pf_gemm_T0_B16`). Used for short chunks (`C <= 320`,
  skipping `muse_dequant` and lazily allocating `pf_w_` only when `P > 320`); long chunks (`C > 320`) use
  `muse_dequant + pf_gemm_T0_B16` (`PART_BF16=1`, halving `pf_part_` from 654 MB to 327 MB).
- `src/kernels/muse/muse_attn.cl` (decode) and `muse_pf_attn.cl` (prompt pass): GQA-16 BF16 DPAS attention (`hi + lo`
  bf16 `P*V`, hardware `intel_convert_bfloat16_as_ushort`). Sliding layers use zero-SLM 2D block reads over the
  8192-row bf16 ring (`TGT=34` decode, `RPW=4` 8-SG prefill); global layers cooperatively dequantize packed 4-bit K/V
  tiles into SLM via `intel_sub_group_block_read8`/`block_write8` (`TGT=128` decode saturating all 256 XVEs, `RPW=4`
  8-SG prefill). Decode fuses reduce + output gate + per-head amax in `muse_attn_reduce_gate`.
  `tests/kernels/muse_attn_test.cc` verifies both decode and prefill (sliding + global, including the `2^-24` f16
  subnormal scale floor) against fp64 softmax.
- `src/runtime/muse/muse_engine.{h,cc}` (`b70_muse_runtime`): validates `qat_quantization_spec.json` at load time,
  one captured decode list (`step`, `generate`), `prefill` in 4096-row chunks with hybrid `C <= 320` direct FQ4 /
  `C > 320` dequant + `pf_gemm_T0_B16`, `profile_step` and prefill profile, residual taps against the golden.
- `tests/runtime/muse_decode_test.cc`: the whole model. `muse_decode_test <snapshot> <ids> [gen] [expected ids]`;
  `MUSE_STEPPED=1`, `MUSE_GOLDEN=<golden.safetensors>`, `MUSE_PROFILE=1` (runs `profile_step` after `generate()`).

## Profiles (where the time goes now)

Decode, one step at position 3,243 / 8,003 (device time by family):

| family | pos 3,243 (ms) | pos 8,003 (ms) |
|---|---|---|
| GEMV gate\|up (`S=1 nc2`) | 12.644 | 12.646 |
| GEMV down (`S=4`) | 6.735 | 6.581 |
| GEMV q\|k\|v\|g (`S=2`) | 3.259 | 3.267 |
| GEMV o_proj (`S=4`) | 1.615 | 1.607 |
| GEMV lm_head (`S=4 nc2`) | 1.218 | 1.201 |
| post-add + norm (3-phase, 26 WGs) | 1.060 | 1.044 |
| attention sliding / global / reduce+gate | 0.646 / 0.354 / 0.412 | 0.638 / 0.617 / 0.439 |
| SwiGLU, gate quant, attn prep, embed+head | 0.414, 0.197, 0.173, 0.040 | 0.406, 0.176, 0.173, 0.039 |
| sum | 28.768 | 28.835 |

Prompt pass:
- 43 ids (`prose.ids`, direct FQ4 GEMM, zero dequant): **68 ms** wall (633.3 ids/s, 5x faster than dequant + GEMM's 339 ms).
- 3,240 ids (`long.ids`, 1,753.1 ms device / 1.781 s wall, 1,819.0 ids/s): GEMMs 1,262.2, dequant 195.2, flash attention 159.5 (sliding 99.9, global 59.6), post-add + norm 51.0, SwiGLU 49.0, attn prep 25.3, gate 10.4.
- 8,000 ids (`8k.ids`, 4,586.1 ms device / 4.613 s wall, 1,734.2 ids/s): GEMMs 3,206.7, flash attention 654.2 (sliding 311.7, global 342.5), dequant 390.8, post-add + norm 124.4, SwiGLU 120.2, attn prep 62.9, gate 25.6.
- 16,384 ids (9.941 s wall, 1,648.1 ids/s): GEMMs 6,368.5, flash attention 2,050.0 (sliding 660.3, global 1,389.7), dequant 782.4; decode at pos 16,384 is 29.75 ms/tok (attn global 1.414 ms).
- 32,768 ids (22.363 s wall, 1,465.3 ids/s): GEMMs 12,619.3, flash attention 6,713.1 (sliding 1,330.8, global 5,382.3), dequant 1,569.6; decode at pos 32,768 is 30.70 ms/tok (attn global 2.458 ms).
- 65,536 ids (54.115 s wall, 1,211.1 ids/s); decode at pos 65,536 is 32.42 ms/tok.

No Muse binary spills registers (each compiled with `ocloc`; zero spill warnings).

## Measured and not kept

- Weight forms: a bf16 table of each group's 16 weights (155 GB/s: one token's linears 108 ms); s4 codes with an fp32
  `(o + 8) * s` bias (not the trained weights - 4th prose id left the f32 judge's top two). Both removed.
- 256-k scale/offset caching `if (qg != last_qg)` inside `gemv.cl`'s `GEMV_FQ4` loop: branch overhead regressed
  `o_proj` 26.4 -> 27.7 us and `gate|up` 246.9 -> 252.1 us.
- Decode sliding attention at `TGT=65/64` (32-key blocks): halved sliding/global decode time slightly (`0.534 + 0.245 ms`)
  but doubled partial traffic regressed `reduce_gate` (`0.821` vs `0.486 ms`, `1.600` vs `1.467 ms` total).
- SLM-staged bf16 prefill attention (`RPW=2`, 4 SGs/WG): 1.5x slower on bf16 K/V (`170.8` vs `111.1 ms` sliding)
  because bf16 K/V already hits L1; cooperative SLM only wins on 4-bit global K/V where it cuts dequant ALU 8x.
- `exp2` in `muse_pf_attn.cl`: cut flash attention by ~36 ms at 3,240 ids (`144.7 -> 108.3 ms`), but shifted
  `long.ids` top-5 logits by ~1.2–1.4 points (`198: 15.02 -> 13.59`); kept `exp` for bit-exactness.
- 4-word `muse_dequant` (200.8 vs 192.4 ms at 3,240 ids) and L2-slab `muse_dequant_slab` + `pf_gemm_T0_B16_R` (cut
  dequant `-66 ms` via L2 residency, but wave-tail quantization at `Mp/256=13` regressed GEMMs `+142 ms`).
- Direct FQ4 `muse_pf_gemm_fq4_A8_B1_S4` on long prompts (`C = 3,240`): 3,843 ms vs 1,772 ms (ALU-bound over 51 row
  tiles); kept via hybrid dispatch for `C <= 320` only.
- `pf_gemm_T0_R` (N-fastest work-group order): slower at 2048- and 4096-row chunks (1,613 against 1,654 ids/s).

## Next, in order

Performance items 1–5 (decode post-add, DPAS decode attention + fused reduce/gate, decode GEMVs, prefill GQA-16
attention / bf16 partials / LUTs / short-chunk direct FQ4 GEMM, and packed 320 B/pos 4-bit global K/V) are complete.
Remaining work:

1. **Serving.** Not started in the server: `b70-serve` dispatch for `muse_glimmer`, an `EngineIface` adapter
   (`prefill` -> the first id pending; `step` returns it and decodes the next; sampled requests draw from
   `MuseEngine::logits()`), the chat format and output parser, template tests (`tests/tokenizer/inkling2*`'s way),
   the README row, `docs/03-models.md` and `docs/17-running-models.md`. Facts gathered: the template is harmony-like -
   the prompt ends `<|start|>assistant`, the model writes ` to=self<|message|>REASONING<|eom|>` then
   `<|start|>assistant to=user<|message|>ANSWER<|eot|>`; tool calls `to=NAME` with an `<atem:function_calls>` XML
   body; `reasoning_effort` low | medium | high | xhigh (default xhigh); EOS 200001 `<|end_of_text|>` and 200008
   `<|eot|>` (`<|eom|>` 200007 is not one); `generation_config.json` T 1.0, top-p 0.95, top-k 64. An untracked draft
   parser is in the worktree (`src/server/toolcall_muse.{h,cc}`, not wired, not built, not tested) - use or discard.
2. **Planner and multi-card.** The planner and the plan test across `--prefill-backend` / `--kv-cache` / one card vs
   `tp` (CLAUDE.md's rule), and `tp` / `pp` if the model goes on two cards.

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
