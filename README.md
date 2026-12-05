# intel-inference-server

**A fast LLM server for one or two Intel Arc Pro B70 cards, written from scratch.** Hand-written Level Zero / OpenCL
kernels tuned for each model it runs - no PyTorch, no vLLM underneath - and an OpenAI-compatible API built for long
coding-agent sessions (opencode and similar).

## Key features

- **Fast speculative decoding, on by default:** each model's MTP head, or a DFlash 2 drafter - **211 t/s** writing
  code with Inkling 2 Mini on one card, **292 t/s** on two; **141 t/s** with Qwen3.8-27B on one card, **178 t/s** on two.
- **Fast prompts:** up to **8,050 t/s** prefill on one card (Qwen4-35B-A3B), **6,267 t/s** on two (Inkling 2 Mini).
- **Long context on modest hardware:** Qwen3.8-27B's full 262,144 tokens on **a single 32 GB card**, Qwen4-35B-A3B's
  524,288 with the int8 KV cache; Inkling 2 Mini's full **1M tokens** on two.
- **Several requests at once:** up to 4 per card sharing one KV cache - **553 t/s** in total with 8 requests on two
  cards (Qwen3.8-27B).
- **One choice to make:** how many requests run at once. The engine sizes context, cards and caches from it, and
  refuses at startup, naming why, anything that does not fit.

## Performance

One session (the 8-request rows: all eight together), greedy, served, tokens a second. All setups, more context lengths, several requests, sampled speeds and
first-token times: [docs/benchmarks.md](docs/benchmarks.md).

| model | setup | prefill | code | prose | tool calls | llama-benchy |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | one card, DFlash 2 | 7,889 (32k) | 289 | 179 | 191 | 197 (4k) |
| Qwen4-35B-A3B | two cards `replica`, 2 requests, DFlash 2 | 12,967 (4k) | 579 | 355 | 359 | 340 (4k) |
| Qwen3.8-Flash-Next | two cards `tp`, DFlash 2 | **6,295** (32k, int8) | **174** | **90** | **148** | 74 (32k) |
| Qwen3.8-Flash-Next | two cards `tp`, DFlash 2, PCIe 5.0 + DDR5 + AVX-512 (projected) | ~6,500-7,000 (32k, int8) | ~193-207 | ~95-102 | ~156-168 | ~79-85 (32k) |
| Inkling 2 Mini | one card, DFlash 2 | 5,164 (4k, int8) | 211 | 153 | 231 | 180 (4k) |
| Inkling 2 Mini | two cards `tp`, DFlash 2 | **6,267** (32k) | **292** | **166** | **311** | 181 (32k) |
| Inkling 2 Mini | two cards `tp`, 8 requests | | 414 | 378 | | |
| Qwen3.8-27B | one card, DFlash 2 | 2,817 (4k, int8) | 141 | 76 | 151 | 111 (4k) |
| Qwen3.8-27B | two cards `tp`, DFlash 2 | **2,794** (4k, int8) | **178** | **98** | **181** | 133 (4k) |
| Qwen3.8-27B | two cards `tp`, 8 requests, MTP | | 354 | 278 | | |

Measured with llama-benchy (cold `--no-cache` / `tg128`) and `tools/bench/served_bench.py` (`code / prose / tool calls`) greedy, one request: [docs/benchmarks.md](docs/benchmarks.md#reproducing-these-numbers).

## Models

The Qwen-family models run from our own int4 quantisation (AutoRound, group 64, GPTQ format) on Hugging Face;
Inkling 2 Mini runs its own release:

- **[Qwen4-35B-A3B](https://huggingface.co/urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ)** - MoE, 256 experts (8 a
  token), linear attention beside sparse attention, MTP head: Qwen3.8-Flash-Next's design at a smaller width, with the
  [DFlash 2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for faster writing (one card, `pp` and
  `replica` with one request a card; `--spec dflash` also under `tp` and with several requests). One card,
  its n-gram table read from the model's drive (a fast NVMe); 262,144 tokens of context, 524,288 with
  `--kv-cache int8`. On two cards `tp`, `pp`, or `replica` for up to 8 requests (MTP).
- **[Qwen3.8-Flash-Next](https://huggingface.co/urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ)** - MoE, 512
  experts (10 a token), linear attention beside sparse attention, MTP head. Two cards, 64 GB of RAM and a fast NVMe
  for its n-gram table (128 GB of RAM with `--n-gram-location ram`).
- **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** - looped MoE (24 layers run as 48
  visits), the release itself (its NVFP4 / MXFP8 experts run exactly), with the
  [DFlash 2 drafter](https://huggingface.co/urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound) for faster writing. One card; two cards
  `tp` for one faster session, `pp` for the 1,048,576-token context with `--kv-cache int8`.
- **[Qwen3.8-27B](https://huggingface.co/urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ)** - dense, linear attention
  beside full attention, MTP head. One card, the full 262,144-token context; with the
  [DFlash drafter](https://huggingface.co/urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound) for faster writing.

## Install

The host needs Linux with the `xe` kernel driver (the container uses the host's kernel); the fast single session on two cards needs peer-to-peer between them (native
from kernel 7.4). The image brings the rest:

```sh
docker pull urakozz/intel-arc-inference-server:1.4.2

# the engine never downloads; fetch the model into the Hugging Face cache once
# Qwen4-35B-A3B, about 41 GB with its n-gram table, and its drafter
hf download urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
hf download RadixArk/Qwen4-35B-A3B-Dflash2   # the DFlash drafter

# Qwen3.8-Flash-Next, about 133 GB: skips 96 GB of the bf16 n-gram table, which only other engines read
hf download urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ \
  --exclude "model-0000[4-9]-*" --exclude "model-0001?-*" --exclude "model-0002[0-3]-*"
hf download urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound   # the DFlash drafter

# Inkling 2 Mini (looped MoE), 20.2 GB, and its drafter
hf download thinkingmachines/Inkling-2-Mini
hf download urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound   # its drafter

# Qwen3.8-27B - all-round classics
hf download urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
hf download urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound   # the DFlash drafter
```

Tarball (no Docker): `intel-inference-server-<version>-linux-x86_64.tar.gz`, extracting to
`intel-inference-server-<version>/` with `bin/b70-serve`, `bin/b70-decode` and the compiled kernels. The host
additionally needs the `xe` kernel driver, Intel's compute runtime (`libze-intel-gpu1`, 26.40.40196.15 or newer,
from Intel's graphics PPA `ppa:kobuk-team/intel-graphics` or the distro) and the Level Zero loader (`libze1`,
1.34.0 or newer); glibc 2.43 or newer. See the tarball's own README.md for details.

```sh
tar -xzf intel-inference-server-1.4.2-linux-x86_64.tar.gz
./intel-inference-server-1.4.2/bin/b70-serve urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ \
    --prefix-split-last --kv-cache int8
```

Or build it yourself: the [Dockerfile](Dockerfile) (`docker build -t urakozz/intel-arc-inference-server .`), or
directly with Intel's compute runtime with `ocloc` and the Level Zero loader, GCC 16 (`g++-16.2`), CMake and Rust (for
the tokenizer):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```

## Run

```sh
# an OpenAI-compatible server on port 8000 (built from source: ./build/src/cli/b70-serve in place of $B70);
# GET /health answers 503 while the model loads, 200 once it serves
B70="docker run --rm --device /dev/dri --group-add $(getent group render | cut -d: -f3) \
    -v $HOME/.cache/huggingface:/root/.cache/huggingface -p 8000:8000 urakozz/intel-arc-inference-server:1.4.2"

# Qwen4-35B-A3B on one card: its DFlash drafter (the default once downloaded, else its MTP head), 262,144 tokens of
# context
$B70 urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel 1 --prefix-split-last
# --kv-cache int8 for 524,288 tokens; --prefill-backend l0-int8 for the faster prompt pass (opt-in); --parallel pp
# (the drafter) or tp (MTP) on two cards. Reasoning effort per request (reasoning_effort): xhigh, high (the default), low or off; earlier
# turns' reasoning is kept in the prompt unless chat_template_kwargs.preserve_thinking is false

# Qwen3.8-Flash-Next on two cards: every layer split over both, the experts in host RAM computed on the CPU (the
# defaults: the fastest session), MTP on
$B70 urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ \
    --prefix-split-last
# context: 65,536 by default; --max-len 131072 or 262144 for longer, with fewer experts kept in VRAM
# --n-gram-location ssd|ram: ssd (the default) reads its n-gram table from the model's drive (wants a fast NVMe),
# ram holds it in host memory

# Inkling 2 Mini: one card, its drafter on by default
$B70 thinkingmachines/Inkling-2-Mini

# Qwen3.8-27B
# Fastest: the DFlash drafter (the default once downloaded) + the int8 prompt pass (opt-in)
$B70 urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ \
    --prefix-split-last \
    --prefill-backend l0-int8

# Full context (262,144) on one 32 GB card: the MTP head + the int8 KV cache
$B70 urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ \
    --prefix-split-last \
    --spec mtp \
    --kv-cache int8
```

You choose one thing: **how many requests run at once**, `--max-num-seqs N`. The engine sizes everything else
from it - context, cards, cache - and refuses at startup, naming why, anything that does not fit.

- **`N = 1` (the default):** one request with the largest context that fits. On two cards every layer is split over
  both (`--parallel tp`) - the fastest single session, at the model's full 262,144 tokens. On one card add
  `--kv-cache int8` to get the full context there too.
- **`N = 2` to `4` on one card, up to `8` on two:** shaped for a coding agent with subagents. On one card the
  requests share the card's KV cache: the main session can use most of it while its subagents run short, and a
  finished session's memory goes to the next request that needs it. A 123k-token prompt runs beside two short ones,
  and an idle session pushed out to make room resumes from the prefix cache in about a second. On two cards every
  card runs its own copy of the model (`--parallel replica`) and its requests share that card's KV cache the same
  way; so do they beside the DFlash draft model (`--spec dflash`). `--parallel tp --max-num-seqs N` (up to 8, up to 4
  with `--spec dflash`) keeps ONE model copy split over both cards and puts the requests on one KV cache split over
  them: about twice `replica`'s KV room, while `replica` stays the default for N above 1; under `tp` each of 4
  requests writes code at **92 t/s** (8 requests: 50 t/s each). Inkling 2 Mini serves
  several requests the same way (up to 4 a card with its DFlash 2 drafter, 8 under `replica`; `tp` 4 with the drafter,
  8 without); with several requests it writes **247 t/s** in total (4 requests, one card; one request alone 165), 304 (8, `replica`) and
  367 (8, `tp`). Qwen4-35B-A3B takes up to 4 requests on one card (1.12x the total of one at a time)
  and 8 under `replica`. Qwen3.8-Flash-Next takes 2 to 4 requests under `--parallel tp` or `pp`, on one KV cache the size of
  one request's context that every request grows into, each request drafting with its own DFlash 2 drafter session; a
  request alone on such a server runs at nearly its `--max-num-seqs 1` speed (tool calls **x0.97** under `tp`, x1.00
  under `pp`), but several are not faster in total - the experts that do not fit the cards are read over PCIe for each
  request.

Speculative decoding and the prefix cache are on by default. Speculative decoding and `--host-experts` switch on a
running server without a reload (`curl localhost:8000/v1/control/reconfigure -d '{"spec": "off"}'`).
A request without sampling fields samples with the model's `generation_config.json` defaults; `"temperature": 0` is
greedy.

All recipes with their context sizes, and every `b70-serve` flag: [docs/17-running-models.md](docs/17-running-models.md).

## Docs

[docs/README.md](docs/README.md) is the index. Start with [docs/04-architecture.md](docs/04-architecture.md) for the
engine, [docs/17-running-models.md](docs/17-running-models.md) for running it, [docs/12-kernels.md](docs/12-kernels.md)
for the kernels.

## Licence

AGPL-3.0-only (see [LICENSE](LICENSE)), with a commercial licence for companies that cannot work under the AGPL.
[LICENSING.md](LICENSING.md) explains which one applies to you.

Written by Jürgen Kozyrev.
