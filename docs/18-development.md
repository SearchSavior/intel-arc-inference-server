# Development: b70-decode

`b70-decode` runs the engine without the server. It reads prompt token ids from a file, runs the same prompt pass and
decode step as `b70-serve`, and writes the generated ids to stdout. Decoding is greedy, so a run is reproducible. Use it to
compare outputs, to measure speed (`--bench`) and to time each GPU launch of a decode step (`--profile`).

```sh
# 128 ids after a prompt, with the MTP drafter
b70-decode <snapshot-or-repo> --ids prompt.ids --prefill --n 128 --spec mtp

# speed: 256 ids generated after a prompt of 4,096
b70-decode <snapshot-or-repo> --bench --prefill-length 4096 --tg 256
```

The binary is in the release tarball and the Docker image, and at `build/src/cli/b70-decode` in a source build.
`tools/oracle/tokenize.py` turns text into an `--ids` file.

## Flags

| flag | default | what it does |
|---|---|---|
| `--ids FILE` | - | prompt token ids, separated by whitespace; the generated ids go to stdout, one a line |
| `--n N` | - | how many ids to generate |
| `--prefill` | off | read the prompt with the chunked prompt pass instead of one decode step per id; always on with `--prefill-length` |
| `--spec auto\|off\|mtp\|dflash`, `--spec-max K` | `off` | the drafter and its most tokens a round, as in the server ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--draft-model PATH` | - | the drafter for `--spec dflash`: DFlash 2 or DSpine for Qwen3.8-27B, DFlash 2 for Inkling 2 Mini |
| `--max-len L\|auto` | `16384` | the context length, prompt plus output; `auto` is the largest that fits, and the default for Inkling 2 Mini |
| `--parallel auto\|1\|tp` | `auto` | one card, or tensor parallel over two ([17-running-models.md](17-running-models.md#two-cards)) |
| `--max-num-seqs N` | `1` | Qwen3.8-Flash-Next: allocate the state of N requests, as the server does, and run one |
| `--kv-cache bf16\|int8` | `bf16` | the format of the KV cache |
| `--prefill-backend l0\|l0-int8` | `l0` | the format of the prompt pass ([16-int8-prefill.md](16-int8-prefill.md)) |
| `--host-experts auto\|gpu\|cpu` | `auto` | how experts held in host memory are computed |
| `--n-gram-location ssd\|ram\|auto` | `ssd` | where the n-gram table is read from; with `ssd`, `--ids` also checks each step's table rows against the card's |
| `--weights-cache DIR` | off | Qwen3.8-Flash-Next and Qwen4-35B-A3B: keep the converted weights in DIR and read them at the next start |

Developer flags:

| flag | default | what it does |
|---|---|---|
| `--bench` | off | time `--tg` generated ids after a context of `--depth` ids or a prompt of `--prefill-length`, and print a Markdown row. With `--ids` and `--n` the greedy ids are printed first, then the bench runs on the same load |
| `--depth D` | `4096` | ids of context before decoding, for `--bench` and `--profile` |
| `--prefill-length N[,N...]` | - | `--bench`: read a prompt of N ids and print its time and speed too. Several lengths run on one load, in order, after one untimed warm-up pass. Cannot be combined with `--depth` |
| `--tg N` | `256` | ids to generate in `--bench` |
| `--audio-seconds S[,S...]` | - | d1-Omni-2B, `--bench`: encode a noise clip of S seconds, then run the pass over it with 1 and 16 questions |
| `--prefill-chunk auto\|4k\|8k\|16k\|N` | `auto` | positions per prompt chunk. A width that does not fit the memory plan is refused |
| `--profile`, `--steps N`, `--repeats R` | off, `32`, `1` | time every launch of the decode step over N steps, and repeat the measurement R times |
| `--dump-taps FILE` | - | Inkling 2 Mini, and Qwen4-35B-A3B on one card: write the drafter's input rows, the top 64 logits and their log-sum-exp for offline analysis of a drafter |
| `--layers N` | all | Qwen3.8-Flash-Next with `--parallel tp`: load only the first N layers |
| `--plan` | off | Inkling 2 Mini: print the memory plan from the checkpoint's headers and exit |

d1-Omni-2B and d1-2B support `--bench` only. Environment variables are in
[environment-variables.md](environment-variables.md).

## Profiling

`--profile` times each launch with Level Zero timestamps and prints the totals per kernel and per layer. Timestamps add
overhead, so take speeds from `--bench`. `B70_PREFILL_PROFILE=1` with `--bench --prefill-length` prints the time of each
phase of the prompt pass, and `2` the time of each kernel.

## Comparing speeds

`b70-serve --spec-fixed-k` drafts and verifies `--spec-max` tokens every round. By default the engine picks the count from
measured costs, so two builds can draft different counts for the same text. Use the flag on both sides when two builds are
compared, and leave it off to measure what users get.

## Host tests

Tests with the CTest label `host` need no GPU, no model files and no `ocloc`:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DB70_DEVICE_KERNELS=OFF
cmake --build build --target host_tests
ctest --test-dir build -L host --output-on-failure
```

`.github/workflows/host-tests.yml` runs them on every push to `main` and every pull request, in the Dockerfile's
`toolchain` stage. The tests that decode WebP need libwebp 7 and are reported as skipped without it. A new test that needs
no device is added to the `B70_HOST_TESTS` list at the end of `tests/CMakeLists.txt`.

Tests that need a GPU fail on a machine without one, and are reported as skipped when `CI` was set at configure time.
Tests that need model files or reference data are skipped when those are absent (`B70_DATA`,
[environment-variables.md](environment-variables.md)).
