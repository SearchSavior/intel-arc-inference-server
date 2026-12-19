# The target model: Qwen3.8-27B

This document describes Qwen3.8-27B (`model_type: qwen3_5`), the engine's first and main model, in the detail the
kernels need: its shapes, the exact math of each layer, and where its bytes are. It is for a reader who wants to see
what one decode step has to compute and read, and why the engine is built the way it is.

A general engine cannot hardcode the things this one hardcodes. Specialising to the model is the whole strategy.

## The other models

Qwen3.8-27B, used for agentic coding, comes first; Qwen3.8-Flash-Next is next in line. Kolibri-1 and
Qwen3.8-Flash-Next (`qwen4_exp`) each have their own engine, specialised the same way. Agnes 3.0 Flash was dropped and
is not supported. Muse-Glimmer 1.0 was dropped; Muse Glimmer 1.5 (below) is served on one card. Ornith 1.5 35B-A3B is not supported; 1.4.2 is the last release that runs
it.

| model | in short |
|---|---|
| Qwen4-35B-A3B | 40 layers: 30 GDN and 10 QSA sparse-attention layers (16 query and 2 KV heads of 256 in the QSA layers, an indexer of 4 query heads of 128), hidden size 2048; a 256-expert top-8 MoE with experts of width 512 plus a shared expert; 4-stream hyper-connections (low rank 256) whose mixers run in int8; a per-layer n-gram embedding table (PLE, 16 heads of 128) read from the model's drive; an MTP head and the DFlash 2 drafter `incoai/Qwen4-35B-A3B-DFlash2` (`RadixArk/Qwen4-35B-A3B-Dflash2` fine-tuned on long context, the same shape). It is Qwen3.8-Flash-Next's design at a smaller width, and the same `qwen4_exp` engine runs both. The experts and dense weights fit one card (19.5 GB of 32 GB): 262,144 tokens of context in bf16 and 524,288 with the int8 KV cache on one card, 1,048,576 on two (`tp`). It runs on one card, `tp`, `replica` and with several requests (up to 4 a card, 8 on `replica`); `--max-len auto` keeps every expert on the cards |
| Qwen3.8-Flash-Next | 12 QSA sparse-attention layers and 36 GDN layers, a 512-expert top-10 MoE, 4-stream hyper-connections and a 51.8 GB n-gram embedding held in host memory. The whole model does not fit two 32 GB cards, so it is served on two cards with part of its routed experts read from host memory. Its chat template is Qwen3.8's byte for byte; its tokenizer is not (the original's split adds `\p{M}`). It reads images through the vision tower Qwen4-35B-A3B uses, with the output width of its own text, 2,560 (see RoPE below) |
| Inkling 2 Mini | `inkling2_loop`: 24 layers run as 48 visits (layers 6-17 three times, the later passes steered by loop controllers); 20 sliding-window layers (1,024 keys) and 4 full-attention layers without RoPE, which are visited 8 times and hold 32 KiB of KV a position; hidden size 2304, 24 query and 8 KV heads of 128; 128 experts of width 1,152, top 8, in the release's own NVFP4 / MXFP8 codes decoded exactly in the kernels; about 3.4 B parameters active per token; trained context 1,048,576. The attention, gate and output projections run int8 (quantised at load). Its own DSpark drafter ships in the release, and a DFlash 2 drafter beside it. One card, `replica` and `tp` (one faster session), and several requests |
| Kolibri-1 | 50 MoE layers (384 experts, top 6, plus a shared expert), 40 of them with sliding-window attention; needs two cards at int4; not served until its tensor-parallel engine |
| d1-Omni-2B | LiquidAI's LFM3 text model (`lfm3_omni`): 24 layers of short convolutions (7 causal taps), full attention under d1's question mask and sliding-window attention (256 keys), hidden size 2048, 16 query and 4 KV heads of 128, the embedding tied to the head. No decode: one prompt pass a request, read at the rows the client asks for. bf16, or W8A8 from our AutoRound export (`--prefill-backend l0-int8`); one card |
| Muse Glimmer 1.5 | Meta's dense 30B (`muse_glimmer`): 52 layers `[sliding, sliding, sliding, global]`, 39 sliding-window layers (2,048 keys incl. the query, RoPE theta 5e5) and 13 global NoPE layers; hidden size 6,656, 32 query and 2 KV heads of 128, SwiGLU 19,968, vocabulary 202,048; sandwich norms, weightless q/k norms with a query scale of 3.87, a sigmoid output gate per element, a normed int4 embedding, a soft-capped head (x 0.196, cap 20). The release was trained for W4A8: asymmetric int4 weights in groups of 256 (fp16 scale and fractional zero point), per-token int8 activations into every linear and `lm_head`, and 4-bit K/V in groups of 32 on the global layers only, those groups in the interleaved `head_dim` order of Meta's runtime. 14.36 GB of text weights (16.0 GB with the vision tower). Served on one card (up to 1,048,576 positions), with `l0` and `l0-int8` prefill, prefix cache, and `--vision on` |

Qwen4-35B-A3B runs its DFlash 2 drafter in every mode it serves in: `tp` verifies up to 7 drafts a round, and several
requests on a card share one batched draft and one 16-row verify (`--spec auto` takes it on one card and `replica`).
Its prompt is built by the release's own chat encoder in code, not a Jinja template, with a reasoning effort per request.

What each model runs, and with which flags, is in [17-running-models.md](17-running-models.md).

## Qwen3.8-27B

### The checkpoint

`urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ`: GPTQ g64 symmetric, int4 weights, bf16 `lm_head`. vLLM serves
the same files, so the two can be compared on identical weights.

Everything below is read from the snapshot's `config.json` and the safetensors headers, not assumed.

```
model_type              qwen3_5         architectures  Qwen3_5ForConditionalGeneration
num_hidden_layers       64
hidden_size             5120
intermediate_size       17408           <- dense MLP, NO MoE
vocab_size              248320          <- lm_head rows; tokenizer has 248077 (doc 11)
head_dim                256
num_attention_heads     24
num_key_value_heads     4               <- GQA 6:1
full_attention_interval 4
attn_output_gate        true            <- q_proj emits q AND a gate: N = 2 x 24 x 256 = 12288
tie_word_embeddings     false
mtp_num_hidden_layers   1
max_position_embeddings 262144
rms_norm_eps            1e-6
dtype                   float16         <- but every unquantised tensor is stored BF16

linear_num_key_heads    16
linear_num_value_heads  48
linear_key_head_dim     128
linear_value_head_dim   128
linear_conv_kernel_dim  4
```

The layer pattern is `[LA, LA, LA, FA] x 16`, with full attention at layers 3, 7, 11, …, 63. That makes 48
linear-attention layers and 16 full-attention layers. The linear-attention layers are GDN (gated delta net): in
place of a cache that grows with the context, each keeps a fixed-size state matrix that every token updates. The
full-attention layers are ordinary softmax attention with GQA (grouped-query attention: 24 query heads share 4
key/value heads, 6 to 1).

Quantisation: GPTQ packing produced by AutoRound, int4, symmetric, `group_size` 64, `desc_act: false`. `lm_head`,
the output projection from the hidden state to vocabulary scores, is not quantised in the checkpoint. 98
`dynamic` exclusion rules keep `mtp.*` and every GDN layer's `in_proj_a` and `in_proj_b` in bf16
([02-formats.md](02-formats.md)).

### Per-layer tensors, from the headers

A GDN layer (layer 0, for example), K to N:

| Tensor | Shape / role | Bytes |
|---|---|---|
| `linear_attn.in_proj_qkv` | 5120 → 10240 = q 16x128 ‖ k 16x128 ‖ v 48x128, int4 | 26.2 MB + 1.6 MB scales |
| `linear_attn.in_proj_z` | 5120 → 6144 (output gate), int4 | 15.7 + 1.0 |
| `linear_attn.in_proj_a`, `in_proj_b` | 5120 → 48 each, bf16 (decay and beta per value head) | 0.5 + 0.5 |
| `linear_attn.conv1d.weight` | `[10240, 1, 4]` bf16, depthwise, 4 taps, over qkv | 0.08 |
| `linear_attn.A_log`, `dt_bias` | `[48]` each | - |
| `linear_attn.norm.weight` | `[128]`, gated RMSNorm per value head | - |
| `linear_attn.out_proj` | 6144 → 5120, int4 | 15.7 + 1.0 |
| `mlp.gate_proj`, `up_proj` | 5120 → 17408 each, int4 | 44.6 + 2.8 each |
| `mlp.down_proj` | 17408 → 5120, int4 | 44.6 + 2.8 |
| `input_layernorm`, `post_attention_layernorm` | `[5120]` | - |

That is about 204 MB per GDN layer, times 48 = 9.8 GB.

A full-attention layer (layer 3, for example):

| Tensor | Shape / role | Bytes |
|---|---|---|
| `self_attn.q_proj` | 5120 → 12288 = 24 heads x 256 x (q ‖ gate), int4 | 31.5 + 2.0 |
| `self_attn.k_proj`, `v_proj` | 5120 → 1024 = 4 x 256 each, int4 | 2.6 + 0.2 each |
| `self_attn.q_norm`, `k_norm` | `[256]`, per-head RMSNorm before RoPE | - |
| `self_attn.o_proj` | 6144 → 5120, int4 | 15.7 + 1.0 |
| `mlp.*` | as above | 133.7 + 8.4 |

That is about 198 MB per full-attention layer, times 16 = 3.2 GB.

At the top level, `embed_tokens` is BF16 `[248320, 5120]`, 2.54 GB, but only one row is gathered per token, so it
costs about no traffic. `lm_head.weight` is BF16 `[248320, 5120]`, 2.54 GB, and is read in full on every token.
Then there is `norm.weight`

The MTP head (multi-token prediction: an extra layer trained to guess the next tokens) is all bf16, 0.85 GB:
`mtp.fc` `[5120, 10240]` (fusing embedding ‖ hidden), `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, one full
transformer layer at the main model's shapes, and `mtp.norm`. It shares `embed_tokens` and `lm_head` with the main
model, so a draft step reads 0.85 + 2.54 GB and the width of `lm_head` matters twice.

The engine loads the MTP head behind `--spec mtp`, which is also what `b70-serve`'s default `--spec auto` picks on
this model. It drafts up to K tokens and verifies them in one step of K + 1 rows (speculative decoding: the main
model checks several guessed tokens for about the cost of one, and keeps those it agrees with). K is chosen per iteration from each request's own acceptance rate, up to
`--spec-max`. With `--spec off` the head is skipped.

### Layer math, checked against the modeling file

This is from `transformers` 5.15, `models/qwen3_5/modeling_qwen3_5.py`. It is the contract the kernels and the CPU
reference ([14-golden-gate.md](14-golden-gate.md)) must both agree on. `x` is one token's hidden vector, `⊙` is
elementwise multiplication, and all norms run in fp32.

**RMSNorm is Gemma-style `(1 + w)`.** `Qwen3_5RMSNorm` (used for `input_layernorm`, `post_attention_layernorm`,
the final `norm`, `q_norm` and `k_norm`) computes `x · rsqrt(mean(x²) + 1e-6) ⊙ (1 + w)`. The `+1` is not in the
weights. The loader bakes it in and stores `1 + w` as fp32, because the reference does the whole product in fp32
and rounding the multiplier back to bf16 would add an error the reference does not have
([13-loader.md](13-loader.md)). `Qwen3_5RMSNormGated`, the GDN output norm, is plain `w` with no `+1`, and
multiplies by `silu(z)` after normalising.

**Decoder layer.** `x += mixer(norm₁(x)); x += mlp(norm₂(x))`, where `mlp(h) = W_down · (silu(W_gate h) ⊙ W_up h)`.
The mixer is GDN or full attention, depending on the layer.

**GDN layer** (`Qwen3_5GatedDeltaNet.forward`, decode path):

```
qkv  = W_qkv h                       # 10240 = q 16x128 | k 16x128 | v 48x128
z    = W_z   h                       # 6144  = 48x128
b, a = W_b h, W_a h                  # 48 each, bf16 weights
qkv  = silu(conv1d_4tap(qkv))        # depthwise over the last 4 tokens; state = previous 3; no bias
β    = sigmoid(b)                    # [48]
g    = -exp(A_log) ⊙ softplus(a + dt_bias)      # [48], fp32
q, k = repeat_interleave(q, 3), repeat_interleave(k, 3)   # v-head h uses k-head h // 3
q, k = l2norm(q), l2norm(k)          # per head, eps 1e-6;  q *= 1/sqrt(128)
per v-head h, state S_h in fp32[128 k x 128 v]:
  S_h  = S_h · exp(g_h)
  kv   = kᵀ S_h                      # [128 v]
  Δ    = (v - kv) ⊙ β_h
  S_h += k ⊗ Δ                       # rank-1 update
  o_h  = qᵀ S_h                      # [128 v]
o    = RMSNormGated(o, z)            # per head: w ⊙ (o · rsqrt(mean(o²)+eps)) ⊙ silu(z)
out  = W_out · o                     # 6144 → 5120
```

The whole recurrence is 48 independent 128x128 fp32 state updates per layer, about 3 MB read and written.
`torch_recurrent_gated_delta_rule` is the 51-line reference; prefill uses the chunked form, which processes many
tokens at once with matrix multiplies.

**Full-attention layer** (`Qwen3_5Attention.forward`):

```
qg = W_q h   viewed as 24 heads x [q 256 | gate 256]   # per-head interleaved, NOT two halves
k  = W_k h   →  4 x 256 ;  v = W_v h  →  4 x 256
q, k = RMSNorm_{1+w}(q), RMSNorm_{1+w}(k)                # over 256, per head
RoPE on the first 64 dims only (partial_rotary_factor 0.25), θ = 1e7,
  inv_freq_i = θ^(-2i/64), i < 32; rotate_half over the 64-slice (non-interleaved halves);
  dims 64..255 pass through
GQA 6:1: q-head j reads kv-head j // 6 ;  scores = q·k / sqrt(256) ; softmax in fp32
attn = softmax(scores) · v  →  24 x 256 = 6144
attn = attn ⊙ sigmoid(gate)                            # gate is 6144, head-major
out  = W_o · attn                                      # 6144 → 5120
```

RoPE (rotary position embedding) encodes each token's position by rotating pairs of query and key dimensions.
`rope_parameters` carries interleaved mRoPE (`mrope_section [11, 11, 10]`), a multi-stream form meant for images
and video. For text the model expands one position id to every stream, so `apply_interleaved_mrope` copies each
frequency onto itself, which is plain RoPE. The loader precomputes `cos/sin[max_model_len, 64]` once.

**Images use the three streams** (Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B; the vision tower is
the same one, only its merger's width follows the model). The text RoPE of all four is the same interleaved mRoPE over
32 frequencies (`theta 1e7`, `partial_rotary_factor 0.25`): frequency `i` takes its angle from the height stream when
`i % 3 == 1 and i < 33`, from the width stream when `i % 3 == 2 and i < 30`, and from the time stream otherwise. A text
token's three positions are equal; an image token at merged-grid row `r`, column `c` after `s` positions sits at
`(s, s + r, s + c)`; text after an image continues at `s + max(rows, cols)`, so it sits at its index plus a shift of
zero or less (the sum over the images before it), and a generated token at its index plus the final shift. Every
attention layer's query and key (the Qwen4 engines' indexer too: its queries and compressed keys, a compressed key at
its group's first token) read the cos/sin row of each frequency's stream from the same table. Everything else keeps the
plain index: the KV slots, the page tables, the GDN layers and (the Qwen4 engines) the PLE n-gram path, which sees the
pad id, as transformers does. A request's images enter the engine as a `runtime::PromptMedia`
(`src/runtime/prompt_media.h`): the positions, the shift and the bf16 rows that replace the embedding rows of the image
pad ids; `set_media` holds them until the next `set_media` - on `runtime::Engine` (one card, its sequence slots,
`--parallel replica`) and `TpEngine` (`tp`) as on the Qwen4 engines. With several sequence
slots each request's shift rides in its row of the row table (`BatchRow::shift`), so one step ropes each request's
token at its own position. The MTP head and the DFlash drafter stay at index positions - they only propose drafts the
target verifies.

**Head.** `logits = W_lm · RMSNorm_{1+w}(x)`. `lm_head` is a separate tensor (`tie_word_embeddings: false`), and
only the last token's logits are needed.

**Per-token state the decode list owns.** Per GDN layer, a conv window `[10240 x 3]` bf16 and
`S[48 x 128 x 128]` fp32; per full-attention layer, a KV ring `[max_model_len x 4 x 256]` x 2 bf16 (the KV cache:
the keys and values of every earlier token); plus `position`

### Byte accounting

`W`, the bytes read per decode token, is the number the performance model divides by, so it is measured from the
files rather than assumed. The index manifest lists 2399 tensors across 6 files, with no duplicated names, 20.03
GB on disk:

| Group | Tensors | GB |
|---|---|---|
| `model.language_model.*.qweight` (int4) | 400 | 12.163 |
| `model.language_model.*.scales` (f16, g64) | 400 | 0.760 |
| `model.language_model.*.qzeros` | 400 | 0.190, dropped at load |
| `model.language_model.*.g_idx` | 400 | 0.012, dropped at load |
| norms, conv1d, A_log, dt_bias, in_proj_a/b (bf16) | 449 | 0.052 |
| `lm_head.weight` (bf16) | 1 | 2.543 |
| `embed_tokens` (bf16, gathered) | 1 | 2.543 |
| `mtp.*` (bf16) | 15 | 0.849 |
| `model.visual.*`, skipped | 333 | 0.921 |

`W` = 12.163 + 0.760 + 0.052 + 2.543 = 15.519 GB read per decode token. The loader's own report of what it makes
resident is 15.540 GB; the difference is tiling pad and norms widened to fp32, itemised in
[13-loader.md](13-loader.md). [05-perf-model.md](05-perf-model.md) uses the loader's figure throughout.

To reproduce: `python3 tools/probe/checkpoint_bytes.py <snapshot>`. It reads the index and the safetensors headers
only, no tensor data, and prints this table, `W`, the `lm_head` int4 and int8 variants and the MTP head.

The engine can read `lm_head` in three forms: bf16 as shipped (2.543 GB); int4 g64, when a self-quantised
checkpoint ships it packed (0.675 GB); or int8 with one fp32 scale per row, quantised at load from the bf16 tensor
(1,271,398,400 + 993,280 B = 1.272 GB, making `W` 14.270 GB). Both CLIs run the int8 head; the tests keep
`loader::LmHeadForm` as the seam through which they select the checkpoint's bf16 head.

### Three facts that drive the design

1. **No MoE.** The hardest kernel family in the larger models of this family is simply absent, so there is no
   grouped GEMM.
2. **vLLM was already at 81.7 % of the roofline on this model** (its early baseline, 31.01 t/s on the first
   stack): 31.01 t/s times 15.540 GB is 482 GB/s of a measured 590. Decode is not won by one big lever but by
   several small ones that multiply ([05-perf-model.md](05-perf-model.md)).
3. **GDN dominates the layer count, not the byte count.** It is 48 of 64 layers, and `sycl-tla` has no example for
   it. But its recurrent state is `48 x 128 x 128 x 4 B` = 3 MB per layer, about 150 MB per token read and
   written across 48 layers, roughly 2 % of `W`. Measured in place, the GDN step kernel is 1.7 % of a decode step
   and runs at 92 % of device bandwidth. GDN is the kernel that must be correct; the linears decide the speed.

### Kernel count, and why it stopped being a worry

At one kernel per operation, the unfused decode step is about 700 kernels, which at design time looked like the
dominant fixed cost. Both halves of that view were measured and both were pessimistic. The decode step is
recorded once into a Level Zero command list (a recorded sequence of kernel launches the GPU can replay without
the host's help) and replayed every token. That list holds 758 launches from 19 modules, and each launch inside
the replayed list costs 0.73 us in place: 0.473 ms, about 1.1 % of a decode step. Fusing kernels just to cut the
launch count is therefore not a lever, and the count went up on purpose when splitting a single-work-group kernel
in two bought 2.4 ms. What the kernels do while they run is the problem; how many there are is not.

### KV and state sizes at the benchmark shape

Per token of context the KV cache holds 16 full-attention layers x 4 KV heads x 256 x 2 (K and V) x 2 B = 64 KB.
At pp4096 + tg256 (a 4096-token prompt and 256 generated tokens), 4352 tokens, that is 285 MB; at
a 16k context it is 1.07 GB. Attention at depth 4096 reads about 270 MB per token, around 1.7 % of `W`.
The GDN conv state is 10240 x 3 x 2 B = 61 KB per layer. A ring KV buffer sized to `max_model_len` is a rounding
error next to the weights, so there is no memory reason for paged KV with one sequence.

### Tokenizer

`Qwen2Tokenizer`, byte-level BPE, 248 044 base + 33 added tokens = 248 077. `lm_head` is padded to 248 320, so the
sampler must never emit ids >= 248 077. The chat template is a separate `chat_template.jinja` (8.9 KB, not in
`tokenizer_config.json`) and uses macros, `namespace`, `raise_exception`, the `is string`, `is iterable` and
`is mapping` tests, thinking mode (`enable_thinking`) and tools. `eos_token_id` is the list `[248046, 248044]`,
that is `<|im_end|>` and `<|endoftext|>`. Details and the pre-tokenizer regex are in
[11-tokenizer-and-chat-template.md](11-tokenizer-and-chat-template.md).

### One lesson from a checkpoint that did not work

An earlier 9B target (32 layers, 24 GDN + 8 full attention, hidden 4096, g128) never loaded in vLLM and turned out
to be broken beyond that. Its one lasting lesson is in the loader: its `model_extra_tensors.safetensors` overlapped
the numbered shards, so the loader deduplicates by tensor name and treats the index as the manifest. The 27B
happens not to need that rule; the next checkpoint may.

## Benchmark command

Served decode speeds, ours and vLLM's alike, are measured with this command:

```bash
uvx llama-benchy --base-url http://<host>:8000/v1 --model "$MODEL" \
  --pp 4096 --tg 256 --concurrency 1 --depth 1 \
  --no-cache --exact-tg --latency-mode generation --extra-body temperature=0
```

Prefill is measured on the device (`b70-decode --bench --prefill-length`) rather than through `llama-benchy`'s `pp`
figure, which includes HTTP ([17-running-models.md](17-running-models.md#benchmarks-and-greedy-runs)).

## Muse Glimmer 1.5

`meta-models/Muse-Glimmer-1.5-30B-INT4` (`model_type: muse_glimmer`, `architectures: MuseGlimmerForConditionalGeneration`,
revision `a40eef960bfbb0afd41ced4ba1fc168f46d968bf`): a dense 30B hybrid sliding/global text model with a 50-layer
vision tower. Every architecture fact below was verified against the checkpoint's `config.json`, `generation_config.json`,
`packed_quant_config.json`, `qat_quantization_spec.json`, `tokenizer.json` and `chat_template.jinja`, and pinned against
`transformers==5.27.1` (`transformers/models/muse_glimmer/configuration_muse_glimmer.py` and
`modeling_muse_glimmer.py`).

### Config and arithmetic (pinned to `transformers==5.27.1`)

```
model_type              muse_glimmer        configuration_muse_glimmer.py:80
num_hidden_layers       52                  39 sliding_attention + 13 full_attention ([s,s,s,f] x 13)
hidden_size             6656
intermediate_size       19968               dense SwiGLU MLP (no MoE)
vocab_size              202048              embed_tokens and lm_head untied (tie_word_embeddings: false)
head_dim                128
num_attention_heads     32
num_key_value_heads     2                   GQA 16:1
sliding_window          2048                2,048 keys inclusive of query (configuration_muse_glimmer.py:134)
max_position_embeddings 1048576             1M trained context
rms_norm_eps            1e-5                input / pre_feedforward / qk / embedding / final norms (line 125)
post_norm_eps           1e-8                post_attention / post_feedforward norms (line 141)
qk_scale_factor         3.87                applied to q after weightless RMSNorm (line 139)
output_multiplier       0.19611613513818404 1 / sqrt(26) on logits before softcap (line 140)
final_logit_softcapping 20.0                20 * tanh(logits * output_multiplier / 20) (line 136)
layer_rope_theta        500000.0 (sliding) / null (global: NoPE) (lines 142, 156-157)
```

Each block's arithmetic and source lines in `modeling_muse_glimmer.py`:

- **Embedding (`MuseGlimmerTextNormedEmbedding`, L415-426):** int4 `embed_tokens` lookup dequantised to bf16, followed
  by a weightless RMSNorm (`rms_norm_eps = 1e-5`) and cast to bf16.
- **Sandwich norms (`MuseGlimmerTextDecoderLayer`, L357-360; `MuseGlimmerTextCenteredRMSNorm`, L109-128):** four per
  layer (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`), all
  zero-centred with gain `1.0 + weight.float()` (L122). Pre-norms use `rms_norm_eps = 1e-5`; post-norms use
  `post_norm_eps = 1e-8`. Residual addition occurs in bf16 after each post-norm.
- **Final norm (`MuseGlimmerTextModel.norm`, L444; `MuseGlimmerRMSNorm`, L88-108):** plain weight `w` (NOT `1 + w`),
  `rms_norm_eps = 1e-5`.
- **Attention (`MuseGlimmerTextAttention`, L262-349):** `q_proj` (`32 x 128 = 4,096`), `k_proj` (`256`), `v_proj`
  (`256`), and per-channel `gate_proj` (`4,096`, L297). Weightless RMSNorm (`1e-5`) on every q and k head (L298), then
  `q = q * 3.87` (L299, L317). Sliding layers apply half-split `rotate_half` RoPE on all 128 dims after q/k norm with
  `theta = 500000.0` (L191, L219-220, L499-500) and a causal window of 2,048 keys including the query (`k in [pos -
  2047, pos]`, L340, L489); the 13 global layers (`l % 4 == 3`) use NoPE (no rotary embedding) and attend to all prior
  keys `[0, pos]`. Attention scores scale by `1 / sqrt(128)`. Before `o_proj`, the attention output is gated
  element-wise by `sigmoid(gate_proj(x))` (L345).
- **MLP (`MuseGlimmerTextMLP`, L129-144):** SwiGLU, `down_proj(silu(gate_proj(x)) * up_proj(x))` with
  `intermediate_size = 19,968`.
- **LM head and softcap (`MuseGlimmerForConditionalGeneration`, L1158-1163):** int4 `lm_head` (`6,656 -> 202,048`),
  then `logits = 20.0 * tanh((logits * 0.19611613513818404) / 20.0)` in fp32.

### Weights, vision formats and BF16 cross-check

From `packed_quant_config.json` and `model.safetensors.index.json` (2,772 total tensors across 4 shards: 1,463 language
model tensors in shards 1-3, 1,309 vision tensors in shard 4):

- **Language model (`fractional_q4`, 418 modules):** `embed_tokens`, `lm_head`, and all 8 linears per layer
  (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `o_proj`, `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`) are packed as
  `weight_packed` (`uint8 [N, K/2]`, low nibble = even column, high nibble = odd column), `weight_scale` (`float16 [N,
  K/256]`) and `weight_offset` (`float16 [N, K/256]`, fractional zero point). Exact dequantisation:
  `bf16(((q.float() + offset.float()) * scale.float()))` per 256-element group along `K`. `q_proj` and `k_proj` rows
  (and their scale/offset rows) are stored in Hugging Face half-split (`rotate_half`) order. All 209 language-model
  norm weights are stored unquantised in bf16.
- **Vision tower (shard 4, 1,309 tensors):** 50-layer ViT (`hidden_size = 1536`, `intermediate_size = 8960`, 16 heads,
  patch 14x14, 2x2 spatial merge -> `vision_adapter` -> `vision_projection` to 6,656): 200 modules (`q_proj`, `k_proj`,
  `proj`, `fc1`) in `int4_affine` (`group_size = 32`, `weight_packed` + `weight_scale` + `weight_min`,
  `bf16(q * scale + min)`) and 100 modules (`v_proj`, `fc2`) in `int8_symmetric` (`group_size = 32`, `weight` int8 +
  `weight_scale` fp16).
- **Cross-check against the BF16 release (`meta-models/Muse-Glimmer-1.5-30B`, rev `4bc2b405`):** comparing all 627
  language-model tensors (`tools/oracle/muse_ref.py weights`) shows 0/627 byte-exact tensors: the BF16 release is the
  pre-QAT continuous checkpoint, whereas `Muse-Glimmer-1.5-30B-INT4` is QAT-trained from it (unquantised norms match to
  cos 0.999999 / max abs 0.03125; quantized linears match within ~0.5 step, worst cos 0.977729 on
  `layers.51.self_attn.v_proj`). Both checkpoints pass `muse_ref.py hfcheck` bitwise against `transformers==5.27.1`.

### Trained QAT recipe and rounding points

From `qat_quantization_spec.json` and `tools/oracle/muse_ref.py`:

| Recipe component | Specification | Engine implementation |
|---|---|---|
| Int4 weights (`fractional_q4` g256) | `bf16((q + offset) * scale)` for all 418 text modules | Applied in every path (`gemv.cl` `GEMV_FQ4`, `muse_pf_gemm_fq4`, `muse_dequant`, `muse_pf_gemm_w4a8`) |
| Per-token int8 activations | Symmetric per-token `sq = f16(max(amax / 127, 2^-24))`, `q = clamp(round_even(x / sq), -127, 127)` before `q\|k\|v\|g`, `o_proj`, `gate\|up`, `down` and `lm_head` | Applied in decode (`muse_prep.cl` `QUANT_ROW`), default `l0` prefill (dequantised bf16 `q * sq`), and native int8 `l0-int8` prefill (`OUT_I8=1`, `muse_pf_gemm_w4a8`) |
| 4-bit KV cache on global layers | Asymmetric uint4 per group of 32 dims with fp16 `scale` and `offset`, K in interleaved order (`16*j..16*j+15` paired with `64+16*j..64+16*j+15`), V contiguous (`32*j..32*j+31`); sliding layers stay bf16 | Applied in both decode and prefill (`muse_prep.cl` `WINDOW == 0`, `muse_attn.cl`, `muse_kv_widen`) |

Rounding points and fp32 operations of the `qat` reference (`tools/oracle/muse_ref.py`):

- Norm variance (`mean(x^2) + eps`), `rsqrt`, and gain multiplication run in fp32, rounded once to bf16 (RNE).
- Activation quantization scale `sq` rounds to fp16 (RNE, subnormals kept, floor `2^-24`); `rint(x / sq)` uses
  round-to-nearest-even; `q * sq` rounds to bf16 before bf16 GEMV/GEMM.
- RoPE cos/sin table is computed in fp64 and stored in fp32; rotation `(x1 * c - x2 * s, x1 * s + x2 * c)` runs in
  fp32 and rounds to bf16.
- Attention scores, softmax (`exp` and `sum`), weighted V accumulation, and `o / l` run in fp32, rounded to bf16
  before the sigmoid gate (`sigmoid(g)` in fp32, product rounded to bf16).
- SwiGLU computes `gt * sigmoid(gt) * up` in fp32 and rounds to bf16 before down-projection activation quantization.
- Linear dot products accumulate in fp32 across split-K slices and round once to bf16 (or remain fp32 into softcap
  at `lm_head`). Softcap `20 * tanh(logits * output_multiplier / 20)` runs in fp32.

### Tokenizer and chat template

- **Vocabulary:** 202,048 ids (`tokenizer.json`, byte-level BPE with regex pre-tokenizer, `tokenizer_config.json`
  `bos_token = <|begin_of_text|>` id `200000`, `eos_token_id = [200001, 200008]` = `<|end_of_text|>` and `<|eot|>`,
  `pad_token = <|finetune_right_pad|>` id `200018`). `tokenizer.json` has `"truncation": null` (no silent truncation).
- **Template and tool calls:** `chat_template.jinja` prepends `<|begin_of_text|>` (id `200000`), supports
  `reasoning_effort` (`low` / `medium` / `high` / `none`, mapped from `enable_thinking`), wraps reasoning in
  `<|thought|>...<|/thought|>` (or `<|reasoning|>`), and formats tool calls as
  `<|atem:function_calls|><|atem:invoke name="..."><|atem:parameter name="...">...</|atem:parameter></|atem:invoke></|atem:function_calls|>`
  (parsed by `server::ChatFormat::muse()` and `tools/toolcall/score.py --format muse`).
- **Default sampling (`generation_config.json`):** `temperature = 1.0`, `top_p = 0.95`, `top_k = 64`.

### Derived sizes

All figures below are **derived** from `config.json` and `src/runtime/muse/muse_sizes.h` (verified against the loaded
bytes at startup):

| Quantity | Formula | Size (**derived**) |
|---|---|---|
| Per-layer int4 weights (`q\|k\|v\|g`, `o`, `gate\|up`, `down`) | `K * N * (1/2 + 4/256)` bytes across 8 linears | 249.56 MB / layer (12.977 GB for 52 layers) |
| `lm_head` (int4) | `6,656 * 202,048 * (1/2 + 4/256)` bytes | 693.47 MB |
| Norms (fp32 widened: 4 per layer + final) | `(52 * 4 + 1) * 6,656 * 4` bytes | 5.56 MB |
| Weights read per decode token (`W`) | 52 layers + `lm_head` + fp32 norms | **13.668 GB** (derived; 590 GB/s floor -> 43.2 t/s ceiling) |
| `embed_tokens` (int4, resident, gathered) | `202,048 * 6,656 * (1/2 + 4/256)` bytes | 693.47 MB |
| Total resident text weights | `W` + `embed_tokens` | **14.362 GB** (derived) |
| Sliding-window KV rings (fixed per request) | `39 layers * 8,192 slots * 2 KV heads * 128 * 2 (K,V) * 2 B` | **327.16 MB** (derived; prefix snapshot keeps 2,047 rows = 81.75 MB) |
| Global KV cache per position (4-bit packed) | `13 layers * 2 KV heads * (128/2 * 2 + 8 * 4) B` = `13 * 320 B` | **4,160 B / pos** (derived; 4.36 GB at 1,048,576 positions) |
| RoPE table (fp32 cos/sin) | `max_len * 128 * 4 B` | 512 B / pos (536.9 MB at 1,048,576 positions) |
| Vision tower (when `--vision on`) | 50-layer quantized ViT + adapter + projection + scratch | ~2.12 GB (derived, depends on `--vision-max-pixels`) |

### Official DFlash 2 drafter

Meta published an official DFlash 2 speculative drafter at `meta-models/Muse-Glimmer-1.5-30B-assistant` (revision
`f8417c12`, `DFlash2DraftModel`: 5 sliding layers, `block_size = 16`, `mask_token_id = 201818`,
`target_layer_ids = [1, 13, 25, 37, 49]`, `selector_rank = 256`, `selector_top_k = 16`). Not yet wired into
`MuseEngine`; `--spec dflash` is refused by name until multi-row verify and the drafter engine are connected.

### Comparison against existing engines

| Block | Nearest existing engine (Qwen3.8-27B / Kolibri-1) | Muse Glimmer 1.5 | Gap / new work |
|---|---|---|---|
| Quantised weights | Int4 symmetric GPTQ g64 (`(q - 8) * s`) | `fractional_q4` g256 (`bf16((q + o) * s)`), incl. `embed_tokens` and `lm_head` | `src/common/fq4.h`, `src/loader/muse15_*`, `GEMV_FQ4` in `gemv.cl`, `muse_pf_gemm_fq4.cl`, `muse_pf_gemm_w4a8.cl` |
| Layer pattern | `[LA, LA, LA, FA]` (GDN + full) or sliding + full MoE | 39 sliding (2,048 keys, RoPE 5e5) + 13 global (NoPE), dense 30B | Dedicated `src/runtime/muse/`, 8,192-row bf16 rings + 4-bit global KV |
| Norms & residual | Pre-norm `1 + w` (or sandwich in Kolibri-1) | Sandwich `1 + w` (`1e-5` pre, `1e-8` post), plain `w` final norm, weightless embedding & q/k norms | `src/kernels/muse/muse_prep.cl` |
| Attention | GQA 6:1 / 8:1, partial RoPE, bf16/int8 KV | GQA 16:1 (32q / 2kv, hd 128), full 128-dim half-split RoPE, q scale 3.87, per-channel sigmoid gate, 4-bit interleaved global KV | `src/kernels/muse/muse_attn.cl`, `muse_pf_attn.cl`, `muse_kv_widen` |
| Activation quant | bf16 decode / opt-in int8 prefill | Trained per-token int8 into every linear and `lm_head` | Fused `QUANT_ROW` / `OUT_I8` in `muse_prep.cl` |
| Output head | Uncapped bf16/int8 `lm_head` | Int4 `lm_head`, `20 * tanh(logits * 0.196116... / 20)` | `muse_head` in `muse_prep.cl` |
| Chat / tool calls | Qwen XML / Hermes / Inkling | `<\|thought\|>` + `<\|atem:function_calls\|>` | `server::ChatFormat::muse()`, `tools/toolcall/score.py --format muse` |
| Vision tower | Qwen VL / Inkling ViT | 50-layer quantized ViT (`int4_affine` + `int8_symmetric` gs=32) | `src/vision/muse_image.*`, `src/runtime/vision/muse_vision.*`, `src/cli/muse_vision_side.h` |
