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
| decode, position 43 | 27.16–27.28 ms a token (36.8 t/s) |
| decode, positions 3,240 / 8,000 / 32,768 / 65,536 | 29.0–29.6 / 29.5–30.0 / 30.05 / 30.13 ms a token (33.2 t/s at 64k) |
| prompt pass (bf16 default), 43 / 3,240 / 8,000 / 32,768 / 65,536 ids | 565–633 (~75 ms) / 1,926.7 / 1,917.8 / 1,729.7 / 1,512.7 ids a second |
| prompt pass (opt-in W4A8, `MUSE_W4A8=1`), 3,240 / 8,000 / 32,768 / 65,536 ids | 3,809.6 / 3,722.1 / 3,319.0 / 2,886.4 ids a second |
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
  as `u32 [K/8][N]` (gemv.cl's layout-0 order, pre-flipped `^ 0x88888888u` to two's-complement signed `s4` so W4A8
  DPAS runs with zero inner-loop xors), the release's f16 scale and offset `[K/256][N]`; the embedding kept in
  the release's row form; norms fp32 (`bf16(1 + w)` for the centred gains); the fp32 RoPE table
  (`muse_rope_table`, cos/sin NOT rounded: the qat recipe rotates in fp32). `tests/loader/muse15_repack_test.cc`.
- `src/kernels/gemv.cl` `GEMV_FQ4` (`FQ4_SIGNED=1`): the decode GEMV makes each weight `bf16((q + o) * s)` in registers
  (the trained bf16 weight exactly) with the hardware fp32 -> bf16 convert, `GEMV_BLOCK2D=8`, `GEMV_AHEAD=2/4`, and
  `GEMV_NCOL=2` (two 16-col tiles per sub-group on `gate|up` and `lm_head`, sharing activation broadcasts). Built for
  Muse's five shapes (`gemv_fq4_*` and `gemv_fq4_nc2_*`, running at 538–569 GB/s). `tests/kernels/muse_gemv_test.cc`.
- `src/kernels/muse/muse_prep.cl`: every step between the linears, rounding where the reference rounds: the embedding
  and its weightless norm; centred norm + int8 activation; q|k|v|g's head norms, query scale 3.87, bf16 Q, RoPE + bf16
  ring on sliding layers or packed 4-bit K/V (`kc`/`vc` u32 + `kv_so` f16 `{s, o}`, 320 B/pos) on global layers;
  one-time 65536-entry device LUTs (`muse_silu_table`, `muse_sig_table`) for prefill SwiGLU (`muse_swiglu_q_tab`) and
  gate (`muse_gate_q_tab`); `OUT_I8=1` (`muse_prep_M4096_I8`) vectorized 4-wide (`ushort4` loads, packed `uint`
  4-byte int8 stores, 2-read SLM group sums, `native_exp2` SiLU/sigmoid, plus zero-SLM zero-barrier SIMD32
  `muse_attn_prep_sl` for sliding layers); 3-phase 26-WG decode post-add + norm (`muse_post_a`, `muse_post_h`,
  `muse_post_norm_q`); 78-WG decode SwiGLU (`muse_swiglu_h` + `muse_quant_row`); hybrid SLM + SIMD32 pairwise
  `wg_sum`; soft-capped head; `muse_dequant`; one-pass 4-bit -> bf16 global K/V widener `muse_kv_widen` (1 KiB/pos
  reusable scratch). `tests/kernels/muse_prep_test.cc`.
- `src/kernels/muse/muse_pf_gemm.cl`: direct on-the-fly FQ4 prefill GEMM (`muse_pf_gemm_fq4_A8_B1_S4`, `NA=8 NB=1 SN=4
  PFD=2`, 256 GRF, zero spills, bit-identical to `muse_dequant + pf_gemm_T0_B16`). Used for short chunks (`C <= 320`,
  skipping `muse_dequant` and lazily allocating `pf_w_` only when `P > 320`); long chunks (`C > 320`) default to
  `muse_dequant + pf_gemm_T0_B16_RG8` (`RASTER_G=8` grouped 2D raster in `pf_gemm.cl`, `PART_BF16=1`, plus a
  VRAM-budgeted resident bf16 weight cache leaving >= 2.5 GiB headroom).
- `src/kernels/muse/muse_pf_gemm_w4a8.cl`: opt-in native group-256 W4A8 prefill GEMM (`muse_pf_gemm_w4a8_RG8`,
  `intel_sub_group_i8_i4_matrix_mad_k32` directly on pre-flipped signed layout-0 FQ4 weights, balanced `128x256` tile
  with 8x A L1 reuse, `RASTER_G=8` 1024x1024 L2 wave, 256 GRF, zero SLM, zero barriers, zero spills, 64 DPAS per
  group rescale, single `block_read2` for `xsum` and `xs`, zero `muse_dequant` and zero bf16 weight cache). Bit-exact
  (`0 / 131,072` differing bits) to host fp32 group-256 W4A8 in `muse_prep_test`; runs at 243 TIOP/s effective (`down`
  256 TIOP/s). Enabled via `MuseEngine(..., pf_w4a8=true)` or `MUSE_W4A8=1`.
- `src/kernels/muse/muse_attn.cl` (decode) and `muse_pf_attn.cl` (prompt pass): GQA-16 BF16 DPAS attention. Decode
  uses zero-SLM 2D block reads over the 8192-row bf16 ring on sliding layers (`TGT=34`) and a single shared 8 KB SLM
  buffer (`smem_kv`, register-held `vso[4]`) for cooperative 4-bit K/V dequant on global layers (`TGT=256`, 512 WGs =
  1,024 SGs saturating all 32/32 thread slots per Xe-core), fusing reduce + output gate + per-head amax in
  `muse_attn_reduce_gate`. Prefill uses `PAIR RB=2` (`KT=64`, 4 SGs/WG = 8 WGs/Xe-core, zero spills, `HEAVY_FIRST`
  descending row dispatch, global layers widened once via `muse_kv_widen` and split into 2048-row sub-launches); the
  default path uses exact `exp()` + `hi + lo` bf16 `P` (8.75 KB SLM), while the opt-in W4A8 path uses `_FAST`
  (`PV_ONE=1 FAST_EXP=1 Q_REG=1`, 4.5 KB SLM, zero spills, 1.85x faster). `tests/kernels/muse_attn_test.cc` verifies
  both decode and prefill against fp64 softmax.
- `src/runtime/muse/muse_engine.{h,cc}` (`b70_muse_runtime`): validates `qat_quantization_spec.json` at load time,
  3-stage overlapped cold load (`LayerReadAhead` 4 `O_DIRECT` readers + 12-thread tiled repack into two 256 MiB pinned
  staging slots + dedicated DMA thread, 6.79 s for 14.37 GB), one captured decode list (`step`, `generate`), `prefill`
  in 4096-row chunks with hybrid `C <= 320` direct FQ4 / `C > 320` exact bf16 (`pf_gemm_T0_B16_RG8` + resident bf16
  weight cache) or opt-in W4A8 (`muse_pf_gemm_w4a8_RG8` + `muse_prep_M4096_I8`), `profile_step` and prefill profile,
  residual taps against the golden.
- `src/runtime/muse/muse_sizes.h` + `tests/runtime/muse_plan_test.cc`: host-only VRAM planner across `--prefill-backend l0` / `l0-int8` and `vision_bytes` headroom (`5,696 B/pos` -> full `1,048,576` context fits on one 32 GB B70 at `21.85 GB` `l0` / `21.41 GB` `l0-int8`).
- Serving (`b70-serve`): `ChatFormat::Kind::Muse` (`src/server/chat_format.{h,cc}`), `MuseOutputStream` (`src/server/toolcall_muse.{h,cc}`, parses `to=self`, `to=commentary`, `to=user`, and `to=NAME` `<atem:function_calls>`), `LoopGuard` Muse branches (`src/server/loop_guard.cc`), `minja` `unique(case_sensitive=...)` + `sort(...)` filters (`third_party/minja/minja.hpp`), `cli::muse::MuseEngineAdapterT` (`src/cli/muse_serve.h`), and `serve_muse` dispatch in `src/cli/b70_serve.cc`. Verified by `template_muse15_test`, `muse_server_test`, `muse_plan_test`, and live `b70-serve` on GPU 1 (`--max-len 8192 --prefill-backend l0-int8` and `--max-len auto` 1M `--prefill-backend l0`: `reasoning_effort`, streaming `enable_thinking: false`, sampled decode, and function tool calling).
- Vision (`--vision on`): host `MuseGlimmerImageProcessor` (`src/vision/muse_image.{h,cc}`, Lanczos-3 aspect-preserving resize + temporal-duplicated 14x14 patches, verified by `muse_image_test`), GPU 50-layer ViT (`src/runtime/vision/muse_vision_tower.{h,cc}`, `src/kernels/muse/muse_vision.cl`, `vis_ln_1536`, `vis_flash_attn_hd96` `RB=1 KT=64`, zero register spills; keeps shard-4 `int4_affine gs=32` / `int8_symmetric gs=32` weights in VRAM at 1.58 GB and dequantizes per linear into a 27.5 MB bf16 slab, 2.08 GB total at default `--vision-max-pixels 4194304`), `MuseEngine::set_media` splicing into `pf_h_`, `cli::MuseVisionSide` (`src/cli/muse_vision_side.h`), and `<|image_start|>`/`<|image_end|>` wrap expansion in `src/server/images.{h,cc}`. Verified against PyTorch CPU oracle (`6x8`: `cos_sim=0.999016` in 24.6 ms; `34x36` multi-window: GPU bf16 vs CPU fp32 `cos_sim=0.989343`, beating PyTorch CPU bf16 `0.988455`, in 83.3 ms) and live `b70-serve --vision on --max-len auto --prefill-backend l0-int8` on GPU 1 (full 1M context + 2.08 GB vision tower on 1 card; geometric shapes 114.2 ms encode, multi-window OCR `"ARC B70"` 80.3 ms encode).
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

Prompt pass (bf16 exact default):
- 43 ids (`prose.ids`, direct FQ4 GEMM, zero dequant): **68–76 ms** wall (~600 ids/s, 5x faster than dequant + GEMM's 339 ms).
- 3,240 ids (`long.ids`, 1.682 s wall, **1,926.7 ids/s**): flash sliding 71.2, flash global 28.4.
- 8,000 ids (`8k.ids`, 4.171 s wall, **1,917.8 ids/s**): GEMMs 3,099.1, flash attention 404.9 (sliding 234.2, global 170.7), dequant 336.4, post-add + norm 127, SwiGLU 122, attn prep 65, gate 26.
- 32,768 ids (`32k.ids`, 18.944 s wall, **1,729.7 ids/s**): flash attention 3,917.8 (sliding 1,076.4, global 2,841.4, down from 6,713.1 ms before `muse_kv_widen` + `PAIR RB=2`), kv widen 9.1.
- 65,536 ids (`64k.ids`, 43.323 s wall, **1,512.7 ids/s**): GEMMs 24,544.2, flash attention 13,423.0 (sliding 2,170.3, global 11,252.7), dequant 2,333.2, kv widen 36.9; decode at pos 65,536 is 33.41 ms/tok (attn global 4.654 ms).

Prompt pass (opt-in W4A8, `MUSE_W4A8=1`, zero dequant, zero bf16 weight cache; matches all 4 greedy tokens on `long.ids`, `8k.ids`, `32k.ids`, and `64k.ids`):
- 3,240 ids (`long.ids`, 0.850 s wall, **3,809.6 ids/s**): GEMMs 684.8, flash attention 52.9 (sliding 37.9, global 15.0), SwiGLU 30.7, post-add + norm 30.1, attn prep 13.6, gate 6.9.
- 8,000 ids (`8k.ids`, 2.149 s wall, **3,722.1 ids/s**): GEMMs 1,685.3 (240+ TIOP/s effective), flash attention 212.6 (sliding 124.0, global 88.6), SwiGLU 76.3, post-add + norm 74.9, attn prep 34.8, gate 16.8; decode at pos 8,003 has `attn global 0.198 ms`.
- 32,768 ids (`32k.ids`, 9.873 s wall, **3,319.0 ids/s**): GEMMs 6,856.4, flash attention 2,089.4 (sliding 575.7, global 1,513.7), SwiGLU 312.8, post-add + norm 307.1, attn prep 144.2, gate 66.9, kv widen 9.2; decode at pos 32,771 is **30.05 ms/tok** (`attn global 0.631 ms`).
- 65,536 ids (`64k.ids`, 22.705 s wall, **2,886.4 ids/s**): GEMMs 13,624.9, flash attention 7,277.9 (sliding 1,163.9, global 6,114.0), SwiGLU 625.5, post-add + norm 609.8, attn prep 287.1, gate 132.4, kv widen 36.9; decode at pos 65,539 is **30.13 ms/tok** (`attn global 1.063 ms`, down from `4.630 ms`).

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
- `pf_gemm_T0_R` (N-fastest work-group order): slower at 2048- and 4096-row chunks (1,613 against 1,654 ids/s);
  `RASTER_G=4` also trailed `RASTER_G=8` slightly (4,387 vs 4,382 ms on 8k).
- Single-SG zero-SLM `RB=2 KT=32` in `muse_pf_attn.cl`: `O = 128 GRF` plus `exp()` temporaries spilled ~120 GRFs in
  `ocloc`; switched to `PAIR RB=2` (`O = 64 GRF/SG`, zero spills).
- In-place 4-bit global prefill attention (33 KB SLM per WG): slower than one-pass `muse_kv_widen` + `PAIR RB=2` bf16
  attention (5.38 s -> 2.84 s at 32k).
- Separate `muse_bf16_to_i8` pre-quantization pass for W4A8: added 626.4 ms at 8k (251.4 ms at 3.2k) and a bf16
  round-trip; replaced by fusing `OUT_I8=1` directly into `muse_prep_M4096_I8` (~59 ms net overhead, zero round-trip).
- Fused `gate|up` SwiGLU epilogue in `pf_gemm.cl`: skipped because interleaving `gate|up` weights across decode,
  loader, and tests saves only ~50 ms (~1.2%) at 8k.
- `W4A8_WIDE=1` (`256x256, NA=4 NB=4`, 64-k fp32 rescale) and `DBUF=1` (full double-buffered `afrag[2]` + `wv[2]`) in
  `muse_pf_gemm_w4a8.cl`: both spilled GRFs (`1,088 B` spill on `DBUF=1`; `W4A8_WIDE=1` regressed 8k from `2,978 ->
  2,428 ids/s`). Interleaving `xsum * wob` into `sub=1,2` also lost 65 ms at 8k vs clean 16-DPAS bursts + end-of-group
  rescale.
- `Q_REG=1` on exact bf16 `muse_pf_attn.cl` (`exp()` + `hi/lo` P): spilled 23 GRFs (`1,472 B`); kept `Q_REG=1` on
  `_FAST` (`PV_ONE=1 FAST_EXP=1`, zero spills) only.

## Next, in order

Performance items 1–5 (decode post-add, DPAS decode attention + fused reduce/gate, decode GEMVs, prefill GQA-16
attention / bf16 partials / LUTs / short-chunk direct FQ4 GEMM, and packed 320 B/pos 4-bit global K/V) are complete.
Remaining work:

1. **Multi-card and prefix cache.** Prefix-cache snapshot hooks on `MuseEngine` and `tp` / `pp` two-card modes if needed.
2. **Benchmarks and docs.** BetterBench scores in `README.md` / `docs/benchmarks.md`, plus `docs/03-models.md` and `docs/17-running-models.md` entries.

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
