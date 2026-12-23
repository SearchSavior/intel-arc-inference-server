# Supported models

This page describes the architecture of each supported model, and Qwen3.8-27B's layer math and memory use in detail. How
to run each model, with its limits and options, is in [17-running-models.md](17-running-models.md).

| Model | Type | Layers | Hidden size | Attention | MLP | Trained context |
|---|---|---|---:|---|---|---:|
| Qwen4-35B-A3B | mixture of experts | 40: 30 gated delta-net, 10 sparse attention | 2,048 | 16 query, 2 KV heads of 256 | 256 experts of width 512, 8 per token, plus a shared expert | 1,048,576 |
| Qwen3.8-Flash-Next | mixture of experts | 48: 36 gated delta-net, 12 sparse attention | 2,560 | 24 query, 2 KV heads of 256 | 512 experts of width 640, 10 per token, plus a shared expert | 262,144 |
| Qwen3.8-27B | dense | 64: 48 gated delta-net, 16 full attention | 5,120 | 24 query, 4 KV heads of 256 | dense, width 17,408 | 262,144 |
| Inkling 2 Mini | looped mixture of experts | 24, run as 48 visits: 20 sliding-window (1,024 tokens), 4 full attention | 2,304 | 24 query, 8 KV heads of 128 | 128 experts of width 1,152, 8 per token | 1,048,576 |
| d1-Omni-2B, d1-2B | dense, one pass per request | 24: short convolutions, full attention, sliding-window attention (256 tokens) | 2,048 | 16 query, 4 KV heads of 128 | dense | 65,536 |

- A **gated delta-net (GDN)** layer is linear attention with a state of fixed size, so its memory does not grow with the
  context.
- **Sparse attention (QSA)** keeps a small index of the context and reads only the blocks of the KV cache each query
  selects.
- **Hyper-connections** (Qwen4-35B-A3B and Qwen3.8-Flash-Next) carry four residual streams between layers in place of
  one.
- The **n-gram embedding table** (the same two models) adds an embedding of the last tokens at one layer. It is 20.8 GB
  for Qwen4-35B-A3B and 51.8 GB for Qwen3.8-Flash-Next, and stays on the model's drive or in host memory.
- **Inkling 2 Mini** runs layers 6 to 17 three times, the later passes steered by loop controllers.
- **d1** reads a prompt once and returns the rows the client asks for. It does not generate text.

## Qwen3.8-27B

### The checkpoint

`urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ`: int4 weights in GPTQ packing, symmetric, group 64. The output head and
the MTP head are bf16 in the file.

```
model_type              qwen3_5         architectures  Qwen3_5ForConditionalGeneration
num_hidden_layers       64
hidden_size             5120
intermediate_size       17408           dense MLP
vocab_size              248320          lm_head rows; the tokenizer has 248077
head_dim                256
num_attention_heads     24
num_key_value_heads     4               GQA 6:1
full_attention_interval 4
attn_output_gate        true            q_proj emits q and a gate: N = 2 x 24 x 256 = 12288
tie_word_embeddings     false
mtp_num_hidden_layers   1
max_position_embeddings 262144
rms_norm_eps            1e-6
dtype                   float16         every unquantised tensor is stored in BF16

linear_num_key_heads    16
linear_num_value_heads  48
linear_key_head_dim     128
linear_value_head_dim   128
linear_conv_kernel_dim  4
```

The layers repeat `[LA, LA, LA, FA] x 16`, with full attention (FA) at layers 3, 7, 11, …, 63 and linear attention (LA)
at the other 48. The linear-attention layers are GDN layers: each keeps a state matrix of fixed size that every token
updates. The full-attention layers are softmax attention with GQA (grouped-query attention: 24 query heads share 4
key/value heads).

### Tensors per layer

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

That is about 204 MB per GDN layer, 9.8 GB for the 48.

A full-attention layer (layer 3, for example):

| Tensor | Shape / role | Bytes |
|---|---|---|
| `self_attn.q_proj` | 5120 → 12288 = 24 heads x 256 x (q ‖ gate), int4 | 31.5 + 2.0 |
| `self_attn.k_proj`, `v_proj` | 5120 → 1024 = 4 x 256 each, int4 | 2.6 + 0.2 each |
| `self_attn.q_norm`, `k_norm` | `[256]`, per-head RMSNorm before RoPE | - |
| `self_attn.o_proj` | 6144 → 5120, int4 | 15.7 + 1.0 |
| `mlp.*` | as above | 133.7 + 8.4 |

That is about 198 MB per full-attention layer, 3.2 GB for the 16.

At the top level, `embed_tokens` and `lm_head.weight` are BF16 `[248320, 5120]`, 2.54 GB each. One row of the embedding
is read per token, and the whole head.

The MTP head (multi-token prediction, a small extra layer that drafts the next tokens) is bf16, 0.85 GB: `mtp.fc`
`[5120, 10240]`, `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, one transformer layer at the main model's shapes, and
`mtp.norm`. It shares `embed_tokens` and `lm_head` with the main model. It is loaded with `--spec mtp`, and with
`--spec auto` when the DFlash 2 drafter is not in the cache.

### Layer math

The math is that of `transformers` 5.15, `models/qwen3_5/modeling_qwen3_5.py`. The kernels and the CPU reference
([14-golden-gate.md](14-golden-gate.md)) both implement it. `x` is one token's hidden vector, `⊙` is elementwise
multiplication, and all norms run in fp32.

**RMSNorm is Gemma-style `(1 + w)`.** `Qwen3_5RMSNorm` (used for `input_layernorm`, `post_attention_layernorm`,
the final `norm`, `q_norm` and `k_norm`) computes `x · rsqrt(mean(x²) + 1e-6) ⊙ (1 + w)`. The `+1` is not in the
weights. The loader adds it and stores `1 + w` as fp32, the precision of the reference's product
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

The recurrence is 48 independent 128x128 fp32 state updates per layer, 3 MB read and written. The prompt pass uses the
chunked form, which processes many tokens at once with matrix multiplies.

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
`rope_parameters` carries interleaved mRoPE (`mrope_section [11, 11, 10]`), a form with one position stream each for
time, height and width. A text token has the same position in all three, which makes it plain RoPE. The loader
precomputes `cos/sin[max_model_len, 64]` once.

**Head.** `logits = W_lm · RMSNorm_{1+w}(x)`. `lm_head` is a separate tensor (`tie_word_embeddings: false`), and only
the last token's logits are computed.

**State per request.** Per GDN layer, a convolution window `[10240 x 3]` in bf16 and `S[48 x 128 x 128]` in fp32; per
full-attention layer, the KV cache `[context x 4 x 256]` for keys and for values.

### Image positions

The vision tower of Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B is the same; only the output width of its merger
follows the model. The three models use interleaved mRoPE over 32 frequencies (`theta 1e7`,
`partial_rotary_factor 0.25`). Frequency `i` takes its angle from the height stream when `i % 3 == 1 and i < 33`, from the
width stream when `i % 3 == 2 and i < 30`, and from the time stream otherwise.

An image token at merged-grid row `r`, column `c`, after `s` positions, sits at `(s, s + r, s + c)`. Text after an image
continues at `s + max(rows, cols)`. Everything outside the rotary embedding keeps the plain index: the KV cache, the GDN
layers and the n-gram table, which sees the pad id. The drafters keep the plain index too; the model verifies what they
propose.

### Memory

The checkpoint holds 2,399 tensors in 6 files, 20.03 GB:

| Group | Tensors | GB |
|---|---|---|
| `model.language_model.*.qweight` (int4) | 400 | 12.163 |
| `model.language_model.*.scales` (f16, g64) | 400 | 0.760 |
| `model.language_model.*.qzeros` | 400 | 0.190, not loaded |
| `model.language_model.*.g_idx` | 400 | 0.012, not loaded |
| norms, conv1d, A_log, dt_bias, in_proj_a/b (bf16) | 449 | 0.052 |
| `lm_head.weight` (bf16) | 1 | 2.543 |
| `embed_tokens` (bf16, gathered) | 1 | 2.543 |
| `mtp.*` (bf16) | 15 | 0.849 |
| `model.visual.*`, loaded with `--vision on` | 333 | 0.921 |

The weights read per decoded token are 15.52 GB with the bf16 output head and 14.27 GB with the int8 head the engine
makes at load (1.27 GB). `python3 tools/probe/checkpoint_bytes.py <snapshot>` prints this accounting for a checkpoint from
its headers.

The KV cache takes 64 KiB per token of context in bf16: 1.07 GB at 16k. `--kv-cache int8` takes about half. The GDN
layers' state is 150 MB per request, whatever its length.

### Tokenizer

`Qwen2Tokenizer`, a byte-level BPE with 248,044 base and 33 added tokens. `lm_head` is padded to 248,320 rows, and the
sampler never returns an id at or above 248,077. `eos_token_id` is the list `[248046, 248044]`, that is `<|im_end|>` and
`<|endoftext|>`. The chat template and tools are described in
[11-tokenizer-and-chat-template.md](11-tokenizer-and-chat-template.md).
