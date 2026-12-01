# Development: b70-decode

`b70-decode` is the engine without the server. It reads prompt token ids from a file, runs them through the same
prompt pass and decode step as `b70-serve`, and writes the generated ids to stdout, greedy. That makes a run exactly
reproducible: the tests and the reference comparisons use it, `--bench` prints a speed row, and `--profile` times
every launch of the decode step.

```
# 128 ids after a prompt, MTP on
./build/src/cli/b70-decode <snapshot-or-repo> --ids prompt.ids --prefill --n 128 --spec mtp

# a speed row: 256 ids generated after 4,096 ids of context
./build/src/cli/b70-decode <snapshot-or-repo> --bench --depth 4096 --tg 256
```

## Flags

The usual flags:

| flag | default | what it does |
|---|---|---|
| `--ids FILE` | - | prompt ids, whitespace-separated; generated ids go to stdout |
| `--n N` | - | ids to generate |
| `--prefill` | off | run the prompt through the chunked prefill |
| `--spec auto\|off\|mtp\|dflash`, `--spec-max K` | `off` | as for `b70-serve` ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--max-len L\|auto`, `--parallel auto\|1\|pp\|tp`, `--kv-cache`, `--prefill-backend` | `16384`, ... | as for `b70-serve` ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--layers N\|auto` | - | load only the first N layers (Kolibri-1, Qwen3.8-Flash-Next) |
| `--host-experts auto\|gpu\|cpu` | `auto` | as for `b70-serve` ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--ple-table auto\|ram\|ssd` | `auto` | as for `b70-serve`; with `ssd`, `--ids` also checks every step's PLE row ids against the card's |

Developer flags:

| flag | default | what it does |
|---|---|---|
| `--bench` | - | time `--tg` generated ids after `--depth` ids of context (or a `--prefill-length N` prompt); prints a markdown row |
| `--depth D` | `4096` | context before decoding, for `--bench` / `--profile` |
| `--prefill-length N` | - | `--bench`: prefill N ids and print the prefill row too |
| `--tg N` | `256` | ids to generate in `--bench` |
| `--prefill-chunk C` | `2048` | positions per prefill chunk, at most 4096 |
| `--profile`, `--steps N`, `--repeats R` | -, `32`, `1` | per-launch timing of the decode step |
| `--pipeline-split auto\|N` | `auto` | with `pp`: where the layers are cut |
| `--dump-taps FILE` | - | Inkling 2 Mini (one card) or Qwen3.8-Flash-Next (one card or `pp`): write the drafter's tap rows (the prompt's last 2048 positions and each generated one), the head's top 64 logits and their log-sum-exp, for an offline drafter acceptance measurement |
| `--keep-ple-experts-in-ram-between-runs` | off | `b70-decode` and `b70-serve`, Qwen3.8-Flash-Next: keep the PLE table and the experts held in host RAM in RAM after the process exits, as files under `/dev/shm` (about 69 GB under `tp`, held until they are removed), so the next run maps the table and copies the experts from their file instead of reading them from the disk again; the experts held in host RAM on every card are neither read nor repacked (while a run holds them, the experts take their 17 GB twice: the file and the pinned copy the cards read). The PLE file is checked against its files (sizes, modification times, inodes) before it is used, the experts' file also against the engine version and which experts each card keeps in host RAM (a different `--parallel` or `--max-len` builds a new one); anything else is loaded as without the flag. `rm /dev/shm/b70-*` gives the memory back. `/dev/shm` must hold both: a tmpfs of half the RAM may not |
| `--spec-fixed-k` | off | `b70-serve`, MTP and DFlash: draft `--spec-max` ids every round and verify them all, instead of the count the measured round costs pick. The adaptive count follows timings, and verify lists of different widths can round a near tie differently, so two builds can write different text from the same greedy request; with the count fixed both sides of a served A/B write the same text. For A/B ratios only - a served number for the README or the benchmarks comes from a default run, and a change that works by moving the adaptive count's choice does not show under it |
| `--plan` | off | print the memory plan from the checkpoint's headers (both cards' with `--parallel pp` or `tp`; with `--max-len`, `--spec`), then exit |

Environment variables (test switches, tool settings, the Hugging Face cache): [environment-variables.md](environment-variables.md).
