# Benchmarks

Every speed the [README](../README.md) quotes, and the rest, per model and setup. Measured on the owner's PCIe 3.0
workstation (DDR4-2133, two Intel Arc Pro B70 with peer-to-peer). Greedy decoding unless a line says sampled; served
through `b70-serve` unless a row says otherwise. How the sets are built and timed: [17-running-models.md](17-running-models.md#how-to-read-the-numbers).

**Prefill** is the model reading your prompt, **decode** is the model writing its answer

### Qwen3.8-Flash-Next

Prefill served (`b70-serve`, DFlash 2, prefix cache on, a cold prompt): time to the first token, and the prompt's
tokens a second over it:

| setup | 32,768-token prompt | 65,545-token prompt |
|---|---:|---:|
| two cards `pp` | 6.13 s (5,342 t/s) | 11.49 s (5,703 t/s) |
| two cards `pp`, int8 prompt pass + int8 KV | 5.77 s (5,681 t/s) | 10.60 s (6,184 t/s) |
| two cards `tp` | 5.61 s (5,840 t/s) | 11.25 s (5,825 t/s) |
| two cards `tp`, int8 prompt pass + int8 KV (`--prefill-backend l0-int8 --kv-cache int8`) | **5.29 s (6,198 t/s)** | **10.64 s (6,163 t/s)** |

The prompt pass alone (`b70-decode`: no drafter, no prefix cache), t/s:

| setup | 32k-token prompt | 128k-token prompt |
|---|---:|---:|
| two cards `pp` | 5,858 | 6,339 |
| two cards `pp`, int8 prompt pass + int8 KV (`--prefill-backend l0-int8 --kv-cache int8`) | 6,350 | **6,903** |
| two cards `tp` | 6,586 | 5,434 |
| two cards `tp`, int8 prompt pass + int8 KV | **6,865** | 5,815 |
| two cards `pp`, PCIe 5.0 x16 + DDR5 (projected) | ~5,800-6,050 (~6,400-6,850 `l0-int8`) | ~5,450-5,700 (~6,200-6,500 `l0-int8`) |
| two cards `tp`, served, PCIe 5.0 x16 + DDR5 (projected) | ~6,500-7,000 `l0-int8` (32k) | |

A short prompt (38-61 tokens, cold) gets its first token in 0.23-0.31 s on `pp` and 0.15-0.19 s on `tp`

Generation, t/s:

| setup | code | prose | tool calls |
|---|---:|---:|---:|
| MTP, two cards `tp` | 109 | 76 | 98-121 |
| DFlash 2, two cards `pp` (`--spec auto`) | 154 (132-169) | **90** (83-94) | 136 (105-177) |
| DFlash 2, two cards `tp` (`--spec auto`) | **180** (150-199) | 89 (84-96) | **146** (109-207) |
| DFlash 2, two cards `pp`, PCIe 5.0 x16 + DDR5 (projected) | ~133-141 | ~89-94 | ~107-190 |
| DFlash 2, two cards `tp`, PCIe 5.0 x16 + DDR5 (projected) | ~193-207 | ~95-102 | ~156-168 |

Sampled at the model's own settings (each model's generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): DFlash 2, two cards `pp` code 98 / prose 64 / tool calls 88-122 t/s, two cards `tp` 102 / 67 / 95-141.

Two requests at once (`--max-num-seqs 2`, two cards `pp`, golden and tool-call sets): 87 t/s in total with MTP against 112
for one request at a time, 59-63 against 58 with MTP off - each request 47-53 t/s with MTP

Prompts that edit or copy code (8k and 32k tokens, MTP with prompt lookup, two cards `pp`): 186-192 t/s quoting a
file, 190-203 re-emitting one, 106-120 renaming in one - 1.24x the 4-row lookup verify overall. Long copied runs are
checked 16 rows at a time; tool calls and prose are as fast as without it (1.00x). On `tp`: 119 t/s quoting (8k),
196-223 re-emitting, 100-120 renaming - 1.21x the 4-row lookup verify (re-emitting 1.45-1.51x, quoting 1.12x, renaming
0.98-1.07x); tool calls 1.00x, code 1.00x, prose 1.05x

The DFlash 2 drafter (up to 7 tokens a round; `--spec auto` on two cards `pp`) against MTP on the same prompts: on
`pp` code 1.04x, prose 1.06x, tool calls 1.01x; on `tp` (`--spec dflash`) tool calls 1.18x, prose 0.99x

`--kv-cache int8` halves Flash-Next's context (12.8 KiB a position against 24.2 KiB) at the same speed: generation and
prefill within 2 % of bf16 in both modes. On `pp`, `--max-len 131072 --kv-cache int8` decodes as fast as bf16 at
65,536

Flash-Next needs at least 64 GB of system RAM with its n-gram table read from the drive (`--n-gram-location ssd`, the
default; a fast NVMe): the experts that do not fit VRAM and the embedding pin 26.5 GB, and the planner keeps 16 GiB
free beside them and the prefix cache. With the table in host memory (`--n-gram-location ram`, 77.5 GB pinned) it
needs 128 GB: with the prefix cache that takes about 104 GB. Measured with `tp` at 65,536 on a PCIe 3.0 x4 NVMe
(3.4 GB/s), the drive against host memory: prefill at 2k / 8k / 32k / 64k 1,240 / 4,557 / 5,422 / 5,292 against
1,254 / 4,550 / 5,450 / 5,324 t/s, the next 64 ids (MTP off) 62.4 / 65.1 / 45.3 / 44.7 against 62.0 / 64.7 / 47.9 /
46.8 t/s

The PCIe 5.0 rows: the host-RAM experts (13-21 % of a DFlash round, 9-13 % of an MTP round) run 2.1-2.6x faster with
PCIe 5.0 x16, DDR5 and an AVX-512 CPU; prefill on `pp` gains up to ~1.25x. The `tp` rows apply the same shares to `tp`'s served numbers (decode x1.07-1.15, prefill x1.05-1.13, as `pp`'s
projection over its measured row); `tp`'s own host-expert share was not measured for this

### Inkling 2 Mini

| setup | code | prose | tool calls |
|---|---:|---:|---:|
| one card | 211.5 (182.9-258.4) | 152.8 (116.6-281.5) | 235.3 (148.3-339.3) |
| two cards `pp` | 221.6 | 286.0 | 181.7 |
| two cards `tp` | **291.9** (270.6-340.3) | 164.2 (152.3-174.6) | **308.9** (219.7-458.5) |
| 2 requests, two cards `replica` (total) | 351 | 452 | 286 |

The one-card and `tp` rows time the answer after the model's reasoning block (Inkling 2 Mini at effort 0 still
reasons first: 0-381 ids before a tool call, 173-1,109 before prose, 526-5,907 before code). Code is four of the five
tasks: the duration parser's reasoning runs past 8,192 ids on both; `tp` prose is four: the speech's reasoning loops.
The `pp` and `replica` rows are not re-measured this way.

Sampled at the model's own settings (generation_config.json names temperature 1.0; top_p 0.95, top_k 50; 8 seeds a prompt, 256 tokens): DFlash 2, one card code 138 / prose 93 / tool calls 114-135 t/s, two cards `tp` 164 / 99 / 137-160.

Prefill served (`b70-serve`, DFlash 2, prefix cache on, a cold prompt, llama-benchy): one card 4k 5,152 t/s with
`l0-int8` and the int8 cache (4,956 with the default `l0` pass and bf16 cache); two cards 32k: `pp` with `l0-int8` and
the int8 cache 7,641, `tp` with the default pass 6,251. llama-benchy tg128 after the prompt: one card 161 (4k), `tp` 194
(32k)

The prompt pass alone (`b70-decode`: no drafter, no prefix cache):

| prefill (`l0-int8`, int8 cache), t/s | 16k | 32k | 64k |
|---|---:|---:|---:|
| one card | 5,109 | 4,698 | 3,982 |
| two cards `pp` | **7,892** | **7,923** | **7,213** |
| two cards `tp` | 7,100 | 6,725 | 5,987 |

| prefill (default `l0` pass, bf16 cache), t/s | 4k | 16k | 64k |
|---|---:|---:|---:|
| one card | 5,194 | 4,901 | 3,922 |

### Qwen3.8-27B

Prefill, t/s:

| setup | 4k prompt | 16k prompt | 32k prompt | 64k prompt | 128k prompt |
|---|---:|---:|---:|---:|---:|
| one card, the default server (DFlash drafter loaded) | 1,861 | 1,792 | 1,662 | 1,420 | 1,087 |
| one card, the default server, `--prefill-backend l0-int8` (opt-in) | **2,519** | **2,343** | **2,186** | **1,858** | **1,427** |
| one card, the prompt pass alone (no drafter) | 2,032 | 1,862 | 1,634 | 1,414 | 1,072 |
| one card, the prompt pass alone, `--prefill-backend l0-int8` (opt-in) | **3,032** | **2,564** | **2,346** | **2,055** | **1,500** |
| two cards `tp`, the default server (DFlash drafter loaded) | 2,500 | - | - | - | - |
| two cards `tp`, the default server, `--prefill-backend l0-int8` (opt-in) | **2,564** | - | 2,958 | - | - |
| two cards `tp`, the prompt pass alone, `--prefill-backend l0-int8` (opt-in) | 3,481 | - | - | - | - |
| two cards, `replica`, 2 requests (total), `--prefill-backend l0-int8` (opt-in) | **4,610** | - | ~4,000 | - | - |

Generation, t/s (several requests: the total; llama-benchy tg128 after 4k / 32k / 128k tokens of context, median of 3):

| setup | code | prose | tool calls | llama-benchy |
|---|---:|---:|---:|---:|
| MTP, 1 request, one card | 135 | 50 | 102 | 67 / 58 / 51 |
| MTP, 1 request, two cards `tp` | 138 | 74 | 115 | 95 / 84 / **69** |
| MTP, 4 requests, one card | 237 | 140 | 122 | |
| MTP, 2 requests, two cards `replica` | 168 | 99 | 144 | |
| MTP, 4 requests, two cards `replica` | 283 | 172 | 168 | |
| MTP, 8 requests, two cards `replica` | 435 | 268 | 206 | |
| DFlash, 1 request, one card | 141 (111-172) | 76 (72-79) | 152 (122-204) | 94 / 83 / 55 (`--kv-cache int8`) |
| DFlash, 1 request, two cards `tp` | 177 (139-218) | 96 (91-103) | 184 (144-257) | **119** / **107** / 68 |
| DFlash, 2 requests, one card | 233 | 98 | 114 | |
| DFlash, 4 requests, one card | **343** | 156 | 128 | |
| DFlash, 2 requests, two cards `replica` | 304 | 126 | 151 | |
| DFlash, 4 requests, two cards `replica` | 433 | 189 | 199 | |
| DFlash, 8 requests, two cards `replica` | **626** | **281** | **211** | |

DFlash is `--spec dflash --draft-model urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound`

Sampled at the model's own settings (each model's generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): DFlash, one card code 132 / prose 60 / tool calls 90-176 t/s, two cards `tp` 152 / 82 / 107-178.

### Ornith 1.5 35B-A3B

Prefill, t/s:

| setup | 4k prompt | 16k prompt | 32k prompt | 64k prompt | 128k prompt | 262k prompt |
|---|---:|---:|---:|---:|---:|---:|
| one card, served (llama-benchy, cold) | 10,625 | | | | | |
| one card, the prompt pass alone (`b70-decode --bench`) | 11,223 | 8,800 | 7,420 | 5,428 | 3,544 | 2,096 |
| two cards `replica`, 2 requests (total) | **19,117** | **13,728** | - | - | - | - |

Generation with MTP, t/s (llama-benchy as above):

| setup | code | prose | tool calls | llama-benchy |
|---|---:|---:|---:|---:|
| 1 request, one card | 224 (217-229) | 192 (181-206) | 228 (163-371) | **196** / 126 / 62 |
| 2 requests, two cards `replica` (total) | **581** | **605** | **453** | |
| 4 requests, one card | ~430 | | | |

The one-card tool calls end at the model's end of answer (36 answers of 26-187 ids, none too short to time, none
left out as a loop); the other tables' tool-call figures still time 256 ids each.

Sampled at the model's own settings (generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): MTP, one card code 236 / prose 169 / tool calls 187-269 t/s.


## Reproducing these numbers

The README's table is measured with two clients anyone can run against their own `b70-serve`:
[llama-benchy](https://github.com/eugr/llama-benchy) (`pip install llama-benchy`, the llama-bench of OpenAI endpoints)
for prefill and plain decode, and [tools/bench/served_bench.py](../tools/bench/served_bench.py) (this repository,
Python's standard library only) for code, prose and tool calls. Start the server for the row, wait until
`GET /health` answers 200, then run the clients one after the other, nothing else on the cards.

The server, per README row (`b70-serve` as in the README's Run section; one card: `--parallel 1`, or a host with one
B70):

| README row | `b70-serve` for code / prose / tool calls | prefill: add | llama-benchy `--pp` |
|---|---|---|---:|
| Inkling 2 Mini, one card | `thinkingmachines/Inkling-2-Mini --parallel 1` | `--prefill-backend l0-int8 --kv-cache int8` | 4096 |
| Inkling 2 Mini, two cards | `thinkingmachines/Inkling-2-Mini --parallel tp` | prefill on `--parallel pp` with `--prefill-backend l0-int8 --kv-cache int8` | 32768 |
| Qwen3.8-27B, one card | `urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --parallel 1 --spec dflash --draft-model urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound` | `--prefill-backend l0-int8` | 4096 |
| Qwen3.8-27B, two cards `tp` | the same with `--parallel tp` | `--prefill-backend l0-int8` | 4096 |
| Ornith 1.5 35B-A3B | `urakozz/Ornith-1.5-35B-A3B-W4A16-AutoRound-GPTQ --parallel 1` | - | 4096 |
| Qwen3.8-Flash-Next, `pp` | `urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ --parallel pp` | `--prefill-backend l0-int8 --kv-cache int8` | 32768 |
| Qwen3.8-Flash-Next, `tp` | `urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ --parallel tp` | `--prefill-backend l0-int8 --kv-cache int8` | 32768 |

Everything else stays at its default: `--spec auto` (it takes the DFlash 2 drafter where one is downloaded; the
startup line `spec: ...` names the proposer), `--max-len auto`, `--max-num-seqs 1`, `--kv-cache bf16` and
`--prefill-backend l0` unless the row adds them. The projected row is a projection for other hardware, not a
measurement.

Code, prose and tool calls (one request at a time, greedy, at most 256 ids each; from a checkout of this repository):

```sh
python3 tools/bench/served_bench.py --url http://localhost:8000
```

It prints one line a request and the README's three columns, each the geometric mean over its requests with the
slowest and fastest request in brackets (the tables here give that range where they spread widely; the README gives
the mean alone): code and prose are five chat tasks each (`tests/golden/bench/`: code - an LRU cache class with its
tests, a duration parser with pytest tests, a refactor of a report function, a C++ blocking queue with a
producer/consumer check, a log-statistics command line tool; prose - a short story, an explanatory essay on tides, a
customer email, a beginner's guide to sourdough, a retirement speech), tool calls the 36 tool-call conversations
(`tests/golden/toolcall/`). All are chat requests with thinking off. Code and prose run to exactly 256 ids (every
task's natural answer is longer); a tool call ends where the model ends its answer (one call, a few dozen ids), so its
speed is that of the call a user's agent receives, not of ids forced after it. An answer of fewer than 8 ids is too
short to time: its line says so and the table leaves it out and says how many were. An answer that is largely a repeat
of itself (more than 30 % of its 16-token windows appeared earlier in it) is printed with a warning and left out, and
the table says how many were: a speculative proposer accepts a loop almost whole, so one loop would inflate a figure.
Each speed is decode only, the ids after the first over the time from the first id to the last. It times the answer
an agent reads: Inkling 2 Mini has no hard "thinking off" (its lowest effort still opens with a reasoning block,
which the server returns as `reasoning_content`), so for a request with reasoning the speed is the ids after it
(`usage.completion_tokens_details.reasoning_tokens`) over the time from the last reasoning id to the last id, and the
request is sent again with `max_tokens` raised by its reasoning ids, so the answer is still 256 ids. The client times the
stream; the README's numbers take the same two times from the server's own record of each request, with the server
started with `--log-requests DIR` and the client given `--server-log DIR` on the same machine (on the box this was
within 0.3 % of the stream's figure).

Prefill (a cold prompt, served, one at a time):

```sh
llama-benchy --base-url http://localhost:8000/v1 --tokenizer <the model's repo id> \
    --pp 4096 --tg 128 --depth 0 --runs 3 --no-cache --exact-tg --extra-body temperature=0
```

The figure is the `pp4096` row's `t/s`: the prompt's tokens over the time to the first streamed token (llama-benchy's
`est_ppt`, the request's network round trip taken off), with the drafter and the prefix cache loaded as served.
`--no-cache` makes every prompt new, so none is a prefix cache hit. Use `--pp 32768` for the rows given at 32k. The
README's llama-benchy column is the `tg128` row of the same command run against the row's code / prose / tool-call
server (the table's second column), at the size its label gives.

Plain decode at a given context (the llama-benchy column above: tg128 after 4k / 32k / 128k tokens of context):

```sh
llama-benchy --base-url http://localhost:8000/v1 --tokenizer <the model's repo id> \
    --pp 2048 --tg 128 --depth 4096 32768 131072 --runs 3 --no-cache --exact-tg --extra-body temperature=0
```

The figure is the `tg128 @ d<depth>` row's `t/s`. llama-benchy writes a continuation of a book, so it is not the
code / prose / tool-call figure: what the drafter guesses right differs with the text.
