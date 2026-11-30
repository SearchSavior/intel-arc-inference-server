# Benchmarks

Every speed the [README](../README.md) quotes, and the rest, per model and setup. Measured on the owner's PCIe 3.0
workstation (DDR4-2133, two Intel Arc Pro B70 with peer-to-peer). Greedy decoding unless a line says sampled; served
through `b70-serve` unless a row says otherwise. How the sets are built and timed: [17-running-models.md](17-running-models.md#how-to-read-the-numbers).

**Prefill** is the model reading your prompt, **decode** is the model writing its answer

### Qwen3.8-Flash-Next

Prefill, t/s:

| setup | 32k-token prompt | 128k-token prompt |
|---|---:|---:|
| two cards `pp` | **3,415** | **2,918** |
| two cards `tp` | 2,234 | 1,980 |

A short prompt (38-61 tokens, cold) gets its first token in 0.23-0.31 s on `pp` and 0.15-0.19 s on `tp`

Generation, t/s:

| setup | code | prose | tool calls |
|---|---:|---:|---:|
| MTP, two cards `tp` | 109 | 76 | 98-121 |
| DFlash 2, two cards `pp` (`--spec auto`) | 128 | 76 | 98-172 |
| DFlash 2, two cards `tp` (`--spec auto`) | **136** | **87** | **113-190** |
| DFlash 2, two cards `pp`, PCIe 5.0 x16 + DDR5 (projected) | ~137-147 | ~81-87 | ~105-198 |
| DFlash 2, two cards `tp`, PCIe 5.0 x16 + DDR5 (projected) | ~143-148 | ~91-95 | ~119-207 |
| MTP, two cards `tp`, PCIe 5.0 x16 + DDR5 (projected) | ~116-119 | ~81-83 | ~104-132 |

Sampled at the model's own settings (each model's generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): DFlash 2, two cards `pp` code 98 / prose 64 / tool calls 88-122 t/s, two cards `tp` 102 / 67 / 95-141. Greedy from the same server: 126 / 75 / 96-161 and 98 / 74 / 95-151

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

Flash-Next needs at least 128 GB of system RAM: the experts that do not fit VRAM, its n-gram table and the prefix
cache take about 104 GB of it

The PCIe 5.0 rows: the host-RAM experts (13-21 % of a DFlash round, 9-13 % of an MTP round) run 2.1-2.6x faster with
PCIe 5.0 x16, DDR5 and an AVX-512 CPU; prefill on `pp` gains up to ~1.25x

### Inkling 2 Mini

| setup | code | prose | tool calls |
|---|---:|---:|---:|
| one card | 231.7 | 282.3 | 179.3 |
| two cards `pp` | 221.6 | 286.0 | 181.7 |
| two cards `tp` | 274.8 | 395.4 | 244.4 |
| 2 requests, two cards `replica` (total) | 351 | 452 | 286 |

Sampled at the model's own settings (generation_config.json names temperature 1.0; top_p 0.95, top_k 50; 8 seeds a prompt, 256 tokens): DFlash 2, one card code 138 / prose 93 / tool calls 114-135 t/s, two cards `tp` 164 / 99 / 137-160. Greedy from the same server: 239 / 127 / 153-224 and 303 / 166 / 162-292

| prefill (`l0-int8`, int8 cache), t/s | 16k | 32k | 64k |
|---|---:|---:|---:|
| one card | 4,680 | 4,015 | 3,227 |
| two cards `pp` | **7,332** | **7,036** | **5,941** |
| two cards `tp` | 6,697 | 6,041 | 5,003 |

| prefill (default `l0` pass, bf16 cache), t/s | 4k | 16k | 64k |
|---|---:|---:|---:|
| one card | 5,037 | 4,522 | 3,183 |

### Qwen3.8-27B

Prefill, t/s:

| setup | 4k prompt | 16k prompt | 32k prompt | 64k prompt | 128k prompt |
|---|---:|---:|---:|---:|---:|
| one card, the default server (DFlash drafter loaded) | 1,894 | 1,792 | 1,662 | 1,420 | 1,087 |
| one card, the default server, `--prefill-backend l0-int8` (opt-in) | **2,457** | **2,343** | **2,186** | **1,858** | **1,427** |
| one card, the prompt pass alone (no drafter) | 2,032 | 1,862 | 1,634 | 1,414 | 1,072 |
| one card, the prompt pass alone, `--prefill-backend l0-int8` (opt-in) | **3,032** | **2,564** | **2,346** | **2,055** | **1,500** |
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
| DFlash, 1 request, one card | **168** | 68 | 120 | 94 / 83 / 55 (`--kv-cache int8`) |
| DFlash, 1 request, two cards `tp` | 181 | 87 | 130 | **119** / **107** / 68 |
| DFlash, 2 requests, one card | 233 | 98 | 114 | |
| DFlash, 4 requests, one card | **343** | 156 | 128 | |
| DFlash, 2 requests, two cards `replica` | 304 | 126 | 151 | |
| DFlash, 4 requests, two cards `replica` | 433 | 189 | 199 | |
| DFlash, 8 requests, two cards `replica` | **626** | **281** | **211** | |

DFlash is `--spec dflash --draft-model urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound`

Sampled at the model's own settings (each model's generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): DFlash, one card code 132 / prose 60 / tool calls 90-176 t/s, two cards `tp` 152 / 82 / 107-178. Greedy from the same server: 136 / 72 / 95-200 and 161 / 97 / 111-223

### Ornith 1.5 35B-A3B

Prefill, t/s:

| setup | 4k prompt | 16k prompt | 32k prompt | 64k prompt | 128k prompt | 262k prompt |
|---|---:|---:|---:|---:|---:|---:|
| one card | 11,223 | 8,800 | 7,420 | 5,428 | 3,544 | 2,096 |
| two cards `replica`, 2 requests (total) | **19,117** | **13,728** | - | - | - | - |

Generation with MTP, t/s (llama-benchy as above):

| setup | code | prose | tool calls | llama-benchy |
|---|---:|---:|---:|---:|
| 1 request, one card | 320 | 341 | 287 | **196** / 126 / 62 |
| 2 requests, two cards `replica` (total) | **581** | **605** | **453** | |
| 4 requests, one card | ~430 | | | |

Sampled at the model's own settings (generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): MTP, one card code 236 / prose 169 / tool calls 187-269 t/s. Greedy from the same server: 228 / 541 / 228-502

