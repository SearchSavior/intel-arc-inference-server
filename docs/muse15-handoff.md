# Muse Glimmer 1.5: handoff to the next agent

Paste this file as the first message of the next session, or point the agent at it. It is written to you, the agent
taking over. Read `CLAUDE.md` first; its rules win over anything here.

## The goal

Serve Meta's Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-INT4`, config `model_type` `muse_glimmer`) on Intel
Arc Pro B70 cards in this engine, the way the other supported models are served. Text only first; the vision tower
(shard 4, 1.66 GB) comes later. The release was trained for one numeric recipe, and the engine has to reproduce that
recipe, not a "close enough" one:

- weights: asymmetric int4 in groups of 256, an fp16 scale and an fp16 fractional zero point per group,
  `w = (q + offset) * scale` (fp32, then bf16). The embedding and lm_head are packed the same way.
- activations: per-token int8 into every linear and into lm_head, `scale = fp16(max(amax / 127, 2^-24))`,
  `q = rtne(x / scale)` clamped to ±127.
- K/V: bf16 on the 39 sliding layers; 4-bit groups of 32 on the 13 global layers (3, 7, ..., 51). K's groups are in the
  interleaved head_dim order of Meta's runtime (in HF order, group j = dims 16j..16j+15 plus 64+16j..64+16j+15). V's
  groups are contiguous.

## Where things stand (branch `claude/epic-einstein-q1y4i4`, draft PR #1 on SearchSavior/intel-arc-inference-server)

Done, and committed:

1. **The CPU reference** `tools/oracle/muse_ref.py` has two recipes. `hf` is transformers 5.27.1's forward on the
   dequantised weights. `qat`, the default, is the trained recipe with the roundings of Meta's ExecuTorch port
   (`pytorch/executorch` `examples/models/muse-glimmer` at `3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574`, which is what
   muse-inference serves). The module docstring lists every rounding point. The commands are `run`, which writes a
   golden set (`embed`, `mixer.L*`, `mlp.L*`, `resid.L*`, `logits`, `tokens`, `nll`), and `facts`.
2. **A tiny checkpoint and the bitwise checks.** `tools/oracle/muse_make_tiny.py` writes an 8-layer model in the
   release's packed format, with window 8, hidden 256, 4/2 heads of 64 and vocab 512.
   `tools/oracle/test_muse_ref.py` holds `hf` bit-exact to transformers (bf16 and fp32, prompt plus a cached decode
   past the window) and `qat` bit-exact to ExecuTorch's `MuseGlimmerModel` (prompt and decode; set `MUSE_ET` to the
   ExecuTorch `examples/models/muse-glimmer` directory). Result: 9 passed with `MUSE_ET`; without it, 7 passed and 2
   skipped.
3. **A real 30B run on the CPU** (`qat`, bf16, the prose prompt encoded with `--bos`, 43 ids, `--gen 8`):
   - perplexity 12.07
   - ids `589 13587 2064 18951 328 8123 517 2858` = " The town had learned to live"
   - 1,019 s wall, peak RSS 12.9 GiB on 4 cores and 15 GiB of RAM
   - `tools/oracle/README.md`, section "Muse Glimmer 1.5 text reference", has the commands. The golden file is not
     committed: regenerate it under `$B70_DATA/oracle-out/muse15/`.
4. **Host numerics** `src/common/fq4.h`:
   - `Fq4Packed` (dequant)
   - `act_int8` / `act_int8_value` (activation codes and the bf16 value the GEMM reads; -0 is kept)
   - `kv_fq4_qdq_k` / `kv_fq4_qdq_v` (4-bit K/V round trips)
   - `f32_to_f16_rne`, which keeps subnormals, unlike `common/bf16.h`'s `f32_to_f16`

   `tests/loader/muse_fq4_fixture_test.cc` holds all of it bit for bit to `tools/oracle/muse_fixture.py`'s fixture
   (`tests/loader/muse_fq4_fixture.safetensors`).
5. **The model as data** `src/model/muse15.{h,cc}`, library `b70_muse_model`:
   - shapes, the layer pattern, the fused linears (`QkvG` = q|k|v|gate, N 8704; `GateUp` N 39936; `OProj`; `Down`;
     `LmHead`)
   - byte counts: 14,361,904,128 packed text bytes; per-position KV of 1024 B on a sliding layer and 320 B on a global
     one
   - `check_muse15_config` and `check_muse15_qat_spec`, which refuse a config that differs and name the key
   - `muse15_desc`, which accepts a 1..52-layer prefix (synthetic checkpoints)

   The test is `tests/model/muse15_test.cc`, with fixtures in `tests/model/muse15/`.

Not verified yet: `muse15.cc` and `muse15_test` have never been compiled. They need GCC 16.2 (static reflection,
`-freflection`). The previous container was still building it from source when the session ended. **Your first job:**
build and run them, fix what fails, and push. Run `ctest -L muse` (`muse15_test`, `muse_fq4_fixture_test`) and then
the whole `ctest -L host` once. When both pass, mark PR #1 ready for review.

## Setting up a container (what worked)

- **Compiler.** The build wants `/usr/local/bin/g++-16.2`. If it is missing, build GCC 16.2.0 from source
  (well over an hour on 4 cores):
  1. Download `gcc-16.2.0.tar.xz` from ftp.gnu.org.
  2. Run `./contrib/download_prerequisites`.
  3. Configure with `--prefix=/usr/local --enable-languages=c,c++ --disable-multilib --disable-bootstrap
     --program-suffix=-16.2`.
  4. Run `make -j4`, then `make install-strip`.

  Needs flex, bison and texinfo.
- **Libraries.** Add the `ppa:kobuk-team/intel-graphics` PPA, then install `libze1`, `libze-dev` (Level Zero 1.34),
  `libwebp-dev`, `libssl-dev`, `pkg-config` and `ccache`.
- **Host build** (no GPU, no ocloc):
  `cmake -S . -B build -G Ninja -DB70_DEVICE_KERNELS=OFF && cmake --build build --target host_tests && ctest --test-dir build -L host`.
- **Python reference.** Create a venv from `tools/oracle/muse_requirements.txt`: torch 2.16 from PyTorch's CPU index
  first, then the file (transformers 5.27.1, torchao 0.18.0, ...). Run Python from the repo root as
  `python -m tools.oracle.<module>`.
- **Weights.** Download `meta-models/Muse-Glimmer-1.5-30B-INT4` with `huggingface_hub` (4 shards, about 16 GB).
  `python tools/oracle/muse_ref.py facts <snapshot>` must report 52 layers, 13 global, all 1463 text tensors present.
- **Reference code** (read, don't vendor):
  - `github.com/meta-models/muse-inference` (linked from the model card)
  - the ExecuTorch directory above, which holds `model/model.py` with the exact runtime numerics
  - transformers' `models/muse_glimmer/modeling_muse_glimmer.py`

## The model, in the terms the kernels need

- **Layers.** 52 layers, `[sliding, sliding, sliding, global]` repeated.
  - Sliding: RoPE (rotate_half, theta 5e5, all 128 dims) over a window of 2048 keys **including the query**
    (`q - 2048 < k <= q`).
  - Global: NoPE over every key.
- **Attention block.** Hidden 6656, 32 q / 2 kv heads × 128 (GQA 16).
  1. q, k, v and an output gate g (width 4096) come from one normed input: one fused int4 GEMM, N 8704.
  2. q and k are RMS-normed per head **without** a gain (eps 1e-5). q is then multiplied by `qk_scale_factor` 3.87
     in fp32, and there is no 1/sqrt(d) beyond that. Check ET's form, `43.7840518911 / sqrt(head_dim)`, which is
     3.87 at d=128.
  3. `o = o_proj(attn * sigmoid(g))`, the gate per element, in bf16.
- **Norms.** Sandwich norms with zero-centred gains: the gain is `bf16(1 + w)` in fp32. eps is 1e-5 before attention
  and the MLP, `post_norm_eps` 1e-8 after them. `F.rms_norm` in fp32, rounded once.
- **MLP.** SwiGLU 19968, computed in fp32 as `g * sigmoid(g) * up` and rounded once.
- **Embedding.** The embedding is int4: dequantise the row, then RMS-norm it **without** a gain. The final norm has a
  **plain** gain. The head is untied: `logits = 20 * tanh(head(x) * 0.19611613513818404 / 20)`, softcap in fp32.
- **Tokens.** Vocab 202048; BOS 200000 (the tokenizer adds it); EOS 200001 and 200008. `generation_config` samples
  with temperature 1.0, top_p 0.95, top_k 64. The trained context is 1,048,576.
- **Packed tensors.** Every packed tensor is `<name>.weight_packed` as uint8 `[N, K/2]`, the low nibble being the even
  column, with f16 `scale` and `offset` of `[N, K/256]`. See `packed_quant_config.json` in the snapshot and
  `muse_ref.linear_weight`.

## Next steps, in order

Follow the procedure the other models went through (Kolibri-1 is the closest dense example: `src/model/kolibri1.*`,
`src/loader/kolibri1_*`, `src/kernels/kolibri/`, the `kolibri` test labels in `tests/CMakeLists.txt`). Read
`docs/14-golden-gate.md` (how the engine is judged against the CPU reference), `docs/13-loader.md`, `docs/12-kernels.md`
and `docs/16-int8-prefill.md` before designing anything.

1. **Loader** (host first, then device): read the packed shards by name into the engine's int4 layout.
   - The engine's native s4 DPAS path (`src/kernels/prefill/pf_moe_w4a8.cl`, `pf_int8.cl`) wants **signed** codes.
     The release's codes are unsigned 0..15 with a fractional offset. Since `(q + o) * s = (q - 8) * s + (o + 8) * s`,
     store `q - 8` as s4 and fold `(o + 8) * s` into a per-group bias term. With int8 activations x, a group's
     contribution is `s * (Σ x·(q-8)) + s * (o + 8) * Σ x`, which needs per-token-per-group activation sums.
     `pf_moe_w4a8.cl` already computes per-64-group activation scales, so check what it can reuse.
   - Prove the repack bit-exact on the host against `Fq4Packed::bf16_at` and the tiny checkpoint before any kernel.
   - Repack fused rows in the order `MuseLinear::parts` gives.
2. **Kernels:** W4A8 GEMM/GEMV for every linear and lm_head, with the int8 activation quantiser fused into the
   producer where it can be. The rest:
   - the gain-less q/k norm plus the query scale
   - RoPE on the sliding layers only
   - sliding-window flash attention (window incl. the query) over a bf16 ring of 2048
   - global attention over 4-bit K/V (quantise on write: K after the q/k norm in the interleaved group order, V after
     v_proj)
   - the sigmoid output gate
   - sandwich norms with the post eps of 1e-8
   - the normed int4 embedding gather
   - the softcapped head

   Per CLAUDE.md, build any performance change as a define in the shared kernel source and carry it to every model
   where it applies.
3. **Runtime and planner:** a plan test (host only) that covers every `--prefill-backend` / `--kv-cache` / one card vs
   `tp` combination at the default and the largest context. A combination that refuses to start is a regression. KV
   bytes per position are already in `Muse15Desc`.
4. **Golden gate:**
   - Run the tiny checkpoint end to end (`muse_make_tiny.py`) against `muse_ref.py run --recipe qat`.
   - Then the real checkpoint truncated to a few layers (`muse15_desc` accepts a prefix).
   - Then the full prose run. Its ids must be `589 13587 2064 18951 328 8123 517 2858`, or must differ only on rows
     the f32 judge (`--mode f32`) calls undetermined.
5. **Serving:**
   - The tokenizer and `chat_template.jinja` need template tests like `tests/tokenizer/inkling2*`, dumped from
     transformers' `apply_chat_template`.
   - Add the server dispatch.
   - Add a README row, with one plain figure per cell.
   - Update `docs/03-models.md` and `docs/17-running-models.md`, which now say "not served yet".

## Rules that bit this work (from CLAUDE.md and the session)

- Commits are signed, with no trailers. No internal spec, plan or task codes in any text: say what is true and the
  measured number.
- One targeted check per change. Decide from the evidence in logs before rerunning.
- Worktrees go under `.claude/worktrees/<name>`, never `git checkout --`, `git restore`, `git reset --hard` or a bare
  `git stash`.
- Tests that need model files or reference data skip with exit 77. Read data from `$B70_DATA`
  (`docs/environment-variables.md`).
- Pitfalls already paid for:
  - `model.to(bf16)` in transformers casts the rotary `inv_freq` to bf16. Build with `_from_config(cfg, dtype=...)`.
  - HF's last hidden state is after the final norm.
  - `common/bf16.h`'s `f32_to_f16` flushes subnormals. The release's scales can be subnormal; use
    `fq4.h`'s `f32_to_f16_rne`.
  - The qat spec's `kv_cache.layer_scope` is a sentence starting with `global_nope_only`.
