# The int8 prompt pass

The prompt pass reads the whole prompt before the first token is generated. It runs in bf16 by default.
`--prefill-backend l0-int8` computes its linear layers in int8, which the matrix engine multiplies at twice the bf16 rate.
This page covers what the option changes, its speed, its accuracy and its limits.

```sh
b70-serve urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --prefill-backend l0-int8 --prefix-split-last
```

The checkpoint is the same. Decode is the same too: it reads the int4 weights and computes in bf16.

## Speed

The gain is largest on Qwen3.8-27B, whose dense layers are most of its prompt pass. [benchmarks.md](benchmarks.md#the-prompt-pass)
lists both passes for every model at 4k and 32k.

## Accuracy

The int8 pass is an approximation of the bf16 pass. Its results differ slightly more from the original model than bf16's,
so it is off by default. On Qwen3.8-27B, compared with the bf16 pass:

| Check | Result |
|---|---|
| Most likely next token, 4k to 64k prompts | the same at 582 of 585 positions |
| Tool calls that copy exact text out of 8k to 99k prompts | 12 of 12 byte-identical |
| Long-prompt check against the CPU reference ([14-golden-gate.md](14-golden-gate.md)) | 32 of 32 rows |

On the mixture-of-experts models a small rounding difference can also change which expert a token is routed to. For the
closest match to the original model, use the default pass.

## What runs in int8

| Model | Linear layers | Experts | KV cache |
|---|---|---|---|
| Qwen3.8-27B | all, except the small `in_proj_a` and `in_proj_b` | - | int8, turned on by the option |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next | the attention and delta-net projections | int4 weights with int8 activations | as `--kv-cache` says |
| Inkling 2 Mini | all | the release's codes | int8, turned on by the option |
| d1-Omni-2B | all, from the W8A8 export | - | none |

The output head and the router keep their default forms.

Activations contain a few channels much larger than the rest, which a single int8 scale would represent poorly. The engine
therefore rotates activations and weights by the same orthogonal matrix, random signs times a Hadamard transform, before
quantising both to int8. The rotation spreads the large channels over all others and cancels in the product:
(x R)(Rᵀ W) = x W. The weights are rotated and quantised on the card from the int4 checkpoint, and kept there when the
memory plan has room.

On Qwen3.8-27B the prompt's attention scores are computed in int8 as well, from the int8 KV cache.

On two cards (`--parallel tp`) each card computes half of every layer's output and the halves are added. On Qwen4-35B-A3B
and Inkling 2 Mini the halves cross between the cards as int8, half the bytes of bf16, which shortens the wait for them:
5 % less time at 4k and 3 % at 32k on Qwen4-35B-A3B, 2 % at both on Inkling. Both cards add the same int8 halves, so they
stay bit-identical. The other models exchange bf16.

## Limits

- On Qwen3.8-27B and Inkling 2 Mini the option turns `--kv-cache int8` on, and an explicit `--kv-cache bf16` beside it is
  refused.
- On one card, Qwen3.8-27B reads chunks of 640 tokens or fewer in bf16, which is faster at that size. The result of a
  prompt can then depend on where its chunks are cut; `--deterministic` keeps int8 at every size
  ([19-reproducibility.md](19-reproducibility.md)).
- The pass needs memory for the rotated weights, so `--max-len auto` can give a shorter context than the bf16 pass with
  the int8 cache ([Qwen3.8-27B](17-running-models.md#qwen38-27b)).
- d1-2B runs the bf16 pass only.
- `POST /v1/control/reconfigure` cannot switch the pass; it needs a restart.

Speculative decoding, the prefix cache, images, several requests and `tp` work with either pass.
