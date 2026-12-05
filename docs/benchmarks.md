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
| two cards `tp` | 5.55 s (5,907 t/s) | 11.25 s (5,825 t/s) |
| two cards `tp`, int8 prompt pass + int8 KV (`--prefill-backend l0-int8 --kv-cache int8`) | **5.21 s (6,295 t/s)** | **10.64 s (6,163 t/s)** |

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
| DFlash 2, two cards `tp` (`--spec auto`) | **174** (147-191) | 90 (87-94) | **148** (110-208) |
| DFlash 2, two cards `pp`, PCIe 5.0 x16 + DDR5 (projected) | ~133-141 | ~89-94 | ~107-190 |
| DFlash 2, two cards `tp`, PCIe 5.0 x16 + DDR5 (projected) | ~193-207 | ~95-102 | ~156-168 |

The `tp` row is served with `--weights-cache`. The first load after the cache's key changes (a new build) writes its
67.6 GB entry (485 s against 28 s from the cache), and a session served right after it, while the drive still writes
that entry out, decoded at 57 / 29 / 104 t/s (code / prose / tool calls); the next load from the cache 170 / 90 / 131,
the one after it 174 / 90 / 148 (the row)

Sampled at the model's own settings (each model's generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): DFlash 2, two cards `pp` code 98 / prose 64 / tool calls 88-122 t/s, two cards `tp` 102 / 67 / 95-141.

One request alone on a `--max-num-seqs 4` server against a `--max-num-seqs 1` server, DFlash 2 on both (each request its
own drafter session), golden and tool-call sets, 256 tokens, same text: `tp` tool calls x0.974, golden cjk x0.895 (code
and prose take other text from their 6th / 9th token: the round's K, chosen from each server's own measured costs; at a
fixed K 7 the same text and the same rounds, x0.900-0.933); `pp` tool calls x0.999, golden code x0.945, prose x0.974,
cjk x0.925. With `--host-experts gpu` (no CPU route): `tp` tool calls x0.991, prose x0.853, cjk x0.879; `pp` tool calls
x0.956, prose x0.911, cjk x0.954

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
| one card | 210.7 (183.6-253.0) | 153.3 (116.2-289.0) | 231.4 (158.2-339.2) |
| two cards `pp` | 221.6 | 286.0 | 181.7 |
| two cards `tp` | **292.2** (271.5-340.9) | 166.0 (155.0-176.6) | **310.5** (221.1-458.6) |
| 2 requests, two cards `replica` (total) | 351 | 452 | 286 |

The one-card and `tp` rows time the answer after the model's reasoning block (Inkling 2 Mini at effort 0 still
reasons first: 0-381 ids before a tool call, 173-1,109 before prose, 526-5,907 before code). Code is four of the five
tasks: the duration parser's reasoning runs past 8,192 ids on both; `tp` prose is four: the speech's reasoning loops.
The `pp` and `replica` rows are not re-measured this way.

Sampled at the model's own settings (generation_config.json names temperature 1.0; top_p 0.95, top_k 50; 8 seeds a prompt, 256 tokens): DFlash 2, one card code 138 / prose 93 / tool calls 114-135 t/s, two cards `tp` 164 / 99 / 137-160.

Several requests at once (`served_bench.py --concurrency N`: N clients, each walking code, prose and the 36 tool
calls in order; greedy; default flags otherwise; measured beside the CPU queue, the `tp` row with it paused). Inkling 2 Mini reasons before every
answer, so the total counts every id the server generated, reasoning included, over the run's wall time; each
request's own speed is its answer's, timed from the server's record of it:

| setup | total, t/s | code total | prose total | tool-call total | each request: code / prose / tool calls (median) | first token (median) |
|---|---:|---:|---:|---:|---|---:|
| 4 requests, one card, DFlash 2 | 247 | 277 | 164 | 121 | 78.2 / 53.3 / 66.3 | 0.39 s |
| 1 request on the same server, DFlash 2 | 165 | 187 | 137 | 115 | 211.7 / 147.5 / 225.0 | 0.35 s |
| 8 requests, two cards `replica`, DFlash 2 | 304 | 328 | 223 | 181 | 51.8 / 32.3 / 45.5 | 0.46 s |
| 8 requests, two cards `tp`, drafter off | **367** | **414** | **378** | **176** | 49.0 / 52.9 / 26.6 | 0.55 s |

- `tp --max-num-seqs 8` starts with the drafter off (`spec: off - under --parallel tp the DFlash 2 drafter serves up
  to 4 requests at once`); its pool: 418 pages of 2,048 (856,064 tokens), one request up to 856,064. One card N 4:
  113 pages (231,424 tokens); `replica` N 8: 113 pages a card.
- A set's total is its ids over the time from its first request to its last answer; the copies drift apart, so the
  sets overlap at their edges. Counting answer ids only, the run totals are 54 / 102 / 101 t/s.
- Spreads, each request (answer t/s): one card code 38.9-92.6, prose 14.6-91.2, tool calls 19.2-306.6; `replica`
  19.6-127.2 / 12.6-110.8 / 10.3-286.7; `tp` 44.7-55.3 / 47.5-59.1 / 9.3-52.0. First token at most 1.52 s on one card,
  1.09 s on `tp`, 1.58 s on `replica` (258 / 278 requests on the two cards). Before each card's next step waited one
  tick for a waiting request, `replica` placed a new request only once a card had no request left decoding: first
  token up to 116 s, 288 t/s in all, every request faster alone (67.5 / 52.9 / 58.3) with the cards half empty.
- No request failed. Left out: the duration parser on every copy (its reasoning runs past 8,192 ids, as with one
  request), on `tp` also the speech (its reasoning loops, as with one request). Every request wrote the same text on
  one card and `tp` (or parted after id 32); under `replica` every prompt's eight copies wrote one text.

Prefill served (`b70-serve`, DFlash 2, prefix cache on, a cold prompt, llama-benchy, nothing else on the cards): one
card 4k 5,164 t/s with `l0-int8` and the int8 cache (4,942 with the default `l0` pass and bf16 cache); two cards 32k:
`pp` with `l0-int8` and the int8 cache 7,999, `tp` with the default pass 6,267. llama-benchy tg128 after the prompt: one
card 180 (4k; a standard deviation of 17 over its three runs, and 150 with a job on the other card), `tp` 181
(32k, standard deviation 9)

The prompt pass alone (`b70-decode`: no drafter, no prefix cache):

| prefill (`l0-int8`, int8 cache), t/s | 16k | 32k | 64k |
|---|---:|---:|---:|
| one card | 5,109 | 4,698 | 3,982 |
| two cards `pp` | **8,649** | **8,398** | **7,414** |
| two cards `tp` | 7,670 | 7,252 | 6,395 |

On two cards `l0-int8` runs the experts' gate||up on a 4-bit copy made at load (3.6 GB a card on `tp`, 6.5 / 5.1 GB on
`pp`), so `pp` at `--max-len auto` plans 2,048-row chunks with the drafter off too; 64k at `--prefill-chunk 4096`:
7,760 t/s.

| prefill (default `l0` pass, bf16 cache), t/s | 4k | 16k | 64k |
|---|---:|---:|---:|
| one card | 5,194 | 4,901 | 3,922 |

### Qwen3.8-27B

Prefill, t/s:

| setup | 4k prompt | 16k prompt | 32k prompt | 64k prompt | 128k prompt |
|---|---:|---:|---:|---:|---:|
| one card, the default server (DFlash drafter loaded) | 1,919 | 1,792 | 1,662 | 1,420 | 1,087 |
| one card, the default server, `--prefill-backend l0-int8` (opt-in) | **2,817** | **2,343** | **2,186** | **1,858** | **1,427** |
| one card, the prompt pass alone (no drafter) | 2,032 | 1,862 | 1,634 | 1,414 | 1,072 |
| one card, the prompt pass alone, `--prefill-backend l0-int8` (opt-in) | **3,032** | **2,564** | **2,346** | **2,055** | **1,500** |
| two cards `tp`, the default server (DFlash drafter loaded) | 2,657 | - | - | - | - |
| two cards `tp`, the default server, `--prefill-backend l0-int8` (opt-in) | **2,794** | - | 2,958 | - | - |
| two cards `tp`, the prompt pass alone, `--prefill-backend l0-int8` (opt-in) | 3,481 | - | - | - | - |
| two cards, `replica`, 2 requests (total), `--prefill-backend l0-int8` (opt-in) | **4,610** | - | ~4,000 | - | - |

With `--prefill-backend l0-int8`, `--max-len auto` sizes one card's context for 4096-row prompt chunks (245,504 with
the DFlash drafter and the int8 cache; `--max-len 262144` for the full context at 2048-row chunks) and runs them to
the prompt's end. Measured served, one card, `--spec auto` (DFlash), one run each against the 2048-row chunks, beside
the CPU queue: cold prompts' first token 3,909 ids 1.49 -> 1.33 s (2,619 -> 2,947 t/s), 15,078 ids 6.20 -> 5.57 s
(2,432 -> 2,705), 30,845 ids 13.61 -> 12.45 s (2,266 -> 2,477); decode on the same text level (code 141 / 141, prose
75 / 75, tool calls x0.996). The served rows' 4k column is measured with the 4096-row chunks (llama-benchy, cold,
nothing else on the cards); their longer prompts predate them. The bf16 pass (the default) runs its
4096-row chunks to the prompt's end too (it kept 2048-row chunks over a prompt's last 6,144+ positions): the default
server, one card, one run each, beside the CPU queue: cold first token 3,909 ids 2.18 -> 2.04 s (1,791 -> 1,919 t/s),
15,078 ids 8.55 -> 8.51 s, 30,845 ids 18.64 -> 18.87 s; decode on the same text level (code 136 / 136, prose 72 / 72,
tool calls x0.996). On two cards `tp` runs 4096-row chunks a card for one request and `pp`
4096-row chunks from 32,768 ids on (below that 2048: pp 16k 3,083 -> 3,004 t/s at 4096), the context still 262,144.
Measured served, the default `tp` server (DFlash), both cards, one run each against 2048 rows: cold first token 3,909
ids 1.62 -> 1.61 s, 15,078 ids 6.06 -> 5.69 s (2,490 -> 2,649 t/s), 30,845 ids 13.28 -> 12.31 s (2,323 -> 2,505); decode
on the same text level (code 169 / 170, prose 98 / 98, tool calls x1.001). `b70-decode` (`l0`, `--spec off`): tp 4k
3,009 -> 2,985, 32k 2,444 -> 2,635 t/s; pp 32k 2,940 -> 2,971.

Generation, t/s (several requests: the total; llama-benchy tg128 after 4k / 32k / 128k tokens of context, median of 3):

| setup | code | prose | tool calls | llama-benchy |
|---|---:|---:|---:|---:|
| MTP, 1 request, one card | 135 | 50 | 102 | 67 / 58 / 51 |
| MTP, 1 request, two cards `tp` | 138 | 74 | 115 | 95 / 84 / **69** |
| MTP, 4 requests, one card | 237 | 140 | 122 | |
| MTP, 2 requests, two cards `replica` | 168 | 99 | 144 | |
| MTP, 4 requests, two cards `replica` | 283 | 172 | 168 | |
| MTP, 8 requests, two cards `replica` | 435 | 268 | 206 | |
| DFlash, 1 request, one card | 141 (111-172) | 76 (72-78) | 151 (116-201) | 94 / 83 / 55 (`--kv-cache int8`) |
| DFlash, 1 request, two cards `tp` | 178 (140-217) | 98 (93-103) | 181 (133-257) | **119** / **107** / 68 |
| DFlash, 2 requests, one card | 233 | 98 | 114 | |
| DFlash, 4 requests, one card | **343** | 156 | 128 | |
| DFlash, 2 requests, two cards `replica` | 304 | 126 | 151 | |
| DFlash, 4 requests, two cards `replica` | 433 | 189 | 199 | |
| DFlash, 8 requests, two cards `replica` | **553** | **311** | **189** | |

DFlash is `--spec dflash --draft-model urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound`

The 8-request `replica` row: eight different code (prose) completion prompts sent together on `/v1/completions`, 256
ids each, `--prefix-cache-gb 4 --max-len auto`, the second of two rounds, its ids over the time from the first request
to the last answer; the tool calls are the 36 requests 8 at a time. Re-measured beside the CPU queue: the prompts now
tokenize one id shorter than when the row read 626 / 281 / 211, and every answer is a different text from id 0, so the
two are not the same measurement. The other several-request rows (2 and 4 requests, one card and `replica`, and the MTP
rows) are from 1.2.0, before the per-card stepping of 1.2.2 and the placement fix that followed it; they are re-measured
with the next full table, by the same method.

Several requests on one card and on two cards, default flags (`--spec auto`), measured beside the CPU queue, the `tp` 8-request row with it paused (`served_bench.py
--concurrency N`: N clients, each walking code, prose and the 36 tool calls in order; a set's total is its ids
over the time from its first request to its last answer):

| setup | total, t/s | code total | prose total | tool-call total | each request: code / prose / tool calls (median) | first token (median) |
|---|---:|---:|---:|---:|---|---:|
| `--parallel tp --max-num-seqs 8` (MTP) | 125 | 354 | 278 | 78 | 50.0 / 38.6 / 11.0 | 1.00 s |
| `--parallel replica --max-num-seqs 8` (DFlash) | **197** | **486** | **298** | **134** | 72.5 / 40.5 / 26.0 | 1.89 s |
| `--parallel tp --max-num-seqs 4` (DFlash), 4 requests | 113 | 297 | 166 | 75 | 86.1 / 51.4 / 25.4 | 1.08 s |
| `--parallel replica --max-num-seqs 4` (DFlash), 4 requests | 153 | 335 | 191 | 111 | **98.8** / **51.6** / **49.0** | 0.95 s |
| one card, `--max-num-seqs 4` (DFlash), 4 requests | 104 | 247 | 150 | 72 | 73.2 / 42.5 / 21.0 | 0.97 s |

- `tp` at 8 requests starts with MTP (`spec: auto -> mtp (--max-num-seqs gives a card 8 requests at once; the DFlash 2
  drafter serves up to 4)`); its steps carry up to 32 rows (8 requests at up to 3 drafts each), its drafts one head pass
  a draft index for all eight; its pool: 219 pages of 2,048 (448,512 tokens), one request up to 262,144. At 4
  requests `tp` runs the DFlash 2 drafter, every request's block in one batched draft pass and up to 32 rows a step;
  its pool 244 pages (499,712 tokens). `replica` at 8: 69 pages a card (141,312 tokens), one request up to 141,312.
- One request alone on a server started with `--max-num-seqs 4` decodes as fast as on a one-request server: one card
  code / prose / tool calls 145.5 / 75.6 / 147.9 t/s against 145.8 / 75.6 / 148.4, `tp` 184.2 / 96.8 / 173.9 against
  185.0 / 94.4 / 168.3 (the same text).
- A tool call's decode under several requests is slowed by the other requests' prompt passes (each prompt chunk stops
  every decoding request on the cards that run it): on `tp` every prompt stops all of them, on `replica` only its card's.
- Spreads, each request: `tp` 8 code 45.4-56.1, prose 29.0-44.4, tool calls 3.7-70.2; `tp` 4 64.1-100.6 / 28.4-55.2 /
  9.8-181.5; `replica` 8 55.3-90.9 / 37.0-44.3 / 8.4-139.3; `replica` 4 74.3-122.8 / 45.0-55.2 / 14.1-146.6; one card 4
  56.2-86.2 / 33.2-48.2 / 7.6-106.1.
- No request failed or looped. The two rename tool calls run to
  the 256-id cap inside their call in every run.

Several requests' prompts in one prompt pass (one card, `--max-num-seqs 4`, DFlash): every prefilling request's next
rows go into one pass, the pass's rows shared among them so prompts sent together end in the same pass and then decode
together. llama-benchy `--pp 2048 --tg 128 --depth 4096 --concurrency 1 4` (cold 6,145-id prompts sent together; its
total is the generated ids over the first request's first token to the last request's last id), measured beside the
CPU queue, one run each:

| setup | llama-benchy total at 1 / N, t/s | first token at N: mean / last |
|---|---:|---:|
| one card, 4 requests: one prompt after another (before) | 128.1 / 38.7 | 9.16 s / 14.69 s |
| one card, 4 requests: one pass, shared (now) | 112.0 / **225.0** | 13.45 s / 13.54 s |
| one card, 4 requests: one pass, the oldest prompt first | - / 41.3 | 10.08 s / 14.54 s |
| two cards `tp`, 8 requests (MTP): one prompt after another / one pass | 94.2 / 52.1 -> 107.8 / **276.3** | 10.95 / 19.56 s -> 18.27 / 18.43 s |
| two cards `tp`, 4 requests (DFlash): before / one pass | 122.7 / 55.8 -> 137.9 / **292.9** | 6.17 / 9.83 s -> 9.20 / 9.27 s |
| two cards `replica`, 8 requests: before / one pass a card | 121.7 / 59.0 -> 100.8 / **405.9** | 10.93 / 18.52 s -> 13.43 / 13.62 s |
| Inkling 2 Mini one card, 4 requests: before / one pass | 175.8 / 83.2 -> 143.4 / **257.0** | 3.77 / 5.66 s -> 5.49 / 5.45 s |
| Inkling 2 Mini two cards `tp`, 8 requests: before / one pass | 113.6 / 94.1 -> 113.7 / **170.2** | 5.18 / 9.26 s -> 9.43 / 9.86 s |

The 1-request figures are different book texts of llama-benchy's (it draws its prompt at random). Sharing the pass
moves every first token to the end of the burst (the mean rises) and brings the last one earlier; the tool-call set of
`served_bench.py --concurrency 4` decodes x1.21 (geomean over the 36 requests, each request's median 46.7 -> 62.5 t/s),
33 of 36 on the same text; on `tp` at 8 requests x1.46 (36 of 36 on the same text), code x1.30, prose x1.08; `replica` at 8 x1.11, code x1.08,
prose x1.18; Inkling `tp` at 8 x1.18, code x1.15, prose x1.05, one card at 4 x1.08.

Sampled at the model's own settings (each model's generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): DFlash, one card code 132 / prose 60 / tool calls 90-176 t/s, two cards `tp` 152 / 82 / 107-178.

### Ornith 1.5 35B-A3B

Prefill, t/s:

| setup | 4k prompt | 16k prompt | 32k prompt | 64k prompt | 128k prompt | 262k prompt |
|---|---:|---:|---:|---:|---:|---:|
| one card, served (llama-benchy, cold) | 10,810 | | | | | |
| one card, the prompt pass alone (`b70-decode --bench`) | 11,223 | 8,800 | 7,420 | 5,428 | 3,544 | 2,096 |
| two cards `replica`, 2 requests (total) | **19,117** | **13,728** | - | - | - | - |

Generation with MTP, t/s (llama-benchy as above):

| setup | code | prose | tool calls | llama-benchy |
|---|---:|---:|---:|---:|
| 1 request, one card | 225 (221-228) | 192 (180-208) | 225 (164-372) | **196** / 126 / 62 |
| 2 requests, two cards `replica` (total) | **581** | **605** | **453** | |
| 4 requests, one card | ~430 | | | |

The one-card tool calls end at the model's end of answer (36 answers of 26-187 ids, none too short to time, none
left out as a loop); the other tables' tool-call figures still time 256 ids each.

Sampled at the model's own settings (generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): MTP, one card code 236 / prose 169 / tool calls 187-269 t/s.

### Qwen4-35B-A3B

Prefill, t/s:

| setup | 4k prompt | 32k prompt |
|---|---:|---:|
| one card, served (llama-benchy, cold), DFlash 2 | 7,132 | 7,889 |
| one card, served (llama-benchy, cold), MTP | 7,881 | 7,912 |
| one card, served, `--prefill-backend l0-int8` (opt-in) | 7,651 | 8,050 |

Generation, t/s (several requests: the total; llama-benchy tg128 after 4k / 32k / 128k tokens of context,
median of 3). One card with one request and `replica` (one request a card) run the DFlash 2 drafter (`--spec auto` once
`RadixArk/Qwen4-35B-A3B-Dflash2` is downloaded); the other rows, and either without the drafter, run MTP. Code is
3 of its 5 tasks on both proposers (code-queue and code-cli repeat themselves and are left out):

| setup | code | prose | tool calls | llama-benchy |
|---|---:|---:|---:|---:|
| 1 request, one card, DFlash 2 | 289 (248-335) | 179 (163-190) | 191 (111-298) | 197 / 182 / 162 |
| 1 request, one card, MTP | 164 (159-167) | 142 (128-154) | 191 (154-275) | 176 / 157 / 137 |
| 4 requests, one card, MTP | 274 | 226 | 160 | |
| 2 requests, two cards `replica` (one a card), DFlash 2 | 579 (252-337 a request) | 355 (159-191) | 359 (108-290) | 340 (4k); prefill 12,967 at 4k (6,569 a request) |
| 8 requests, two cards `replica`, MTP | 372 | 327 | 248 | |

The drafter against MTP on the same server and text (served golden and tool-call sets, one request at a time, the
DFlash 2 drafter's t/s over MTP's): `pp` code 337 against 220 (x1.53), prose 153 against 151 (x1.01), tool calls x1.04
(geomean of 36); `replica` (one request a card) code 345 against 201 (x1.71), prose 151 against 146 (x1.03), tool calls
x1.02 (the golden code answer repeats its Python and Go programs, which favours the drafter; tool calls are the
plainer measure). `--spec auto` takes the drafter there; under `tp` (up to 3 drafts a round: no 8-row verify lists at a `tp`
card's widths) and with several requests a card it keeps MTP.

The next ids with MTP off (`b70-decode`, one card, 4k prompt): 144 t/s with the bf16 cache. Four requests sent
together on one card (`--max-num-seqs 4`) write 1.12x the total of the same four sent one at a time.

At `--max-len auto` one card plans 262,144 tokens with the bf16 cache and 524,288 with `--kv-cache int8`; at 262,144
the card holds 28.3 of its 32.5 GB, the model 19.5 GB of it. The n-gram table is read from
the model's drive (`--n-gram-location ssd`, the default), as for Qwen3.8-Flash-Next.

Sampled at the model's own settings (generation_config.json; 8 seeds a prompt, 256 tokens): MTP, one card code
147 / prose 132 / tool calls 166 t/s.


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
| Qwen4-35B-A3B, one card | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel 1` | `--prefill-backend l0-int8` | 4096 |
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

Several requests: llama-benchy 1 against N (`--pp 2048 --tg 128 --depth 4096`, a cold prompt each, greedy), the
server started with `--log-requests DIR`:

```sh
python3 tools/bench/benchy_n.py --url http://localhost:8000 --tokenizer <the model's repo id> \
    --log-dir DIR --out OUT --concurrency 1 4
```

It runs llama-benchy once at each concurrency and prints, from the server's records of the run, a table per
concurrency: the total t/s (the generated ids over the first request's first token to the last request's last id),
each request's own t/s, the first-token times (mean and last), the prompt phase (the first request's start to the
last first token) and the decode-only total after all prompts are in, beside llama-benchy's own tg row. `--model
MODEL --out OUT` starts and stops the server itself; `--analyze LOG_DIR` reprints the table from an existing run's
records.
