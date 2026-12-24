# Environment variables

This page lists the environment variables that `b70-serve`, `b70-decode`, the tests and the scripts in `tools/` read.

None of them is needed to run the engine, which configures itself, and a command-line flag overrides the variable of the
same setting. The diagnostic and test variables are for development; leave them unset in production.

## For users

| variable | default | what it does |
|---|---|---|
| `HF_HOME` | `~/.cache/huggingface` | the Hugging Face cache a repo id is looked up in: `$HF_HOME/hub/models--<org>--<name>`, at the revision `refs/main` names |
| `B70_API_KEY` | no key | `b70-serve`'s `--api-key` when the flag is not given, so that the key stays out of the process list. The Helm chart sets it from the Secret named by `apiKeySecret`. An empty value is the same as unset |
| `B70_API_KEYS_FILE` | no file | `b70-serve`'s `--api-keys` when the flag is not given: the file of named keys, their hashes and limits. The Helm chart mounts it from the Secret named by `apiKeysSecret`. Refused together with `B70_API_KEY` or `--api-key`. An empty value is the same as unset |
| `ZE_AFFINITY_MASK` | every card | read by the Level Zero driver: the cards the process sees. With `ZE_AFFINITY_MASK=1` it sees only the second card, as device 0 |
| `B70_HOST_MARGIN_GB` | `16` | Qwen4-35B-A3B and Qwen3.8-Flash-Next: the host memory in GiB, from 1 to 64, that stays free when the n-gram table, the host experts and the prefix cache are pinned. A host with 64 GB that runs Qwen4-35B-A3B with `--n-gram-location ram` may need a lower value, such as 4 |
| `B70_LOOP_GUARD` | `on` | `off` turns the [repetition guard](#the-repetition-guard) of `b70-serve` off |
| `B70_KV_CACHE` | `bf16` | the default of `--kv-cache`: `bf16` or `int8` |
| `XDG_CACHE_HOME` | `~/.cache` | the cache directory. `b70/session-lookup/` under it holds the session recordings (`--session-record`, `--session-lookup`), and `b70/` the record of the n-gram table's check |
| `XDG_RUNTIME_DIR` | `/tmp` | where `--vision-sidecar on` makes the private directory of the daemon's socket |
| `XDG_STATE_HOME` | `~/.local/state` | the state directory. `b70/thinking/` under it holds the signature key and the ids of the signed thinking blocks of `/v1/messages`. With `--prefix-cache-disk DIR` they are in `DIR/thinking` |

A variable with a value outside its list or range is refused at start.

### The repetition guard

`b70-serve` stops a chat request that repeats itself:

- **Exact repetition.** The same 16 to 256 tokens three times in a row.
- **Repeated sentences, in the reasoning only.** Three different sentences, each written three times within the last 1,500
  tokens. With speculative decoding two sentences are enough when 90 % of the drafts of the last 256 tokens were accepted.

Inside the reasoning the server closes the reasoning and the model goes on to answer. In the answer the request ends with
`finish_reason` `length`. The guard never acts inside a tool call or a fenced code block, nor on a request with
`ignore_eos`. Each case writes one log line that starts with `loop guard:`.

## Diagnostics

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_PREFILL_PROFILE` | the prompt pass | off | `1` times each phase of the prompt pass, `2` also names the kernel of every launch, `3` adds each launch's grid. `b70-decode --bench --prefill-length` prints the table on stderr. It adds a host wait per phase; under `--parallel tp` it adds none and prints each card's kernels and idle time. d1-Omni-2B reads `2` only |
| `B70_Q4_PROFILE` | `b70-decode --bench`, Qwen4-35B-A3B and Qwen3.8-Flash-Next | off | a number R: after the bench, print each launch's mean device time over R replays |
| `B70_STEP_LOG` | `b70-serve` with several requests | off | `1` prints one line on stderr per scheduler round: the time, rows and requests of the prompt call, the time and requests of the decode step, and the time of the admissions. A second line splits each decode round, from the end of the one before to its own end, into parts in ms that add up to it: `grants` and `prompt` (admissions, the prompt call), `choose` (each request's draft count, its pages), the draft call and the verify call (`build` on the host, `submit`, `wait` for the cards, `read` what came back, with the number of waits; the verify's `rows` is the time its lists wait for n-gram rows from the drive), `accept`, `commit`, `streams` (the tokens through each request's text and tool-call rules), `ends` (finished requests) and `rest`. A draft and verify submitted together count as the verify. Under `--parallel replica` each card has its own rounds, and with no drafter or lookup one round covers both |
| `B70_MOE_COUNTS` | the prompt pass of Qwen4-35B-A3B and Qwen3.8-Flash-Next | off | a file: the number of rows each expert received, appended after each prompt call. `tools/probe/moe_routing.py <file>` summarises it |
| `B70_Q4_LOAD_HASH` | the loader, Qwen models | off | `1` prints a hash of every loaded buffer, read back from the card. It adds up to a minute to the load |
| `B70_PF_GDN_DUMP` | the prompt pass | off | a directory that receives the inputs of three delta-net calls |
| `B70_GIT_SHA` | `b70-decode --bench` | `unknown` | the commit printed in the bench row |

## Engine settings for development

Each variable replaces a choice the engine makes itself.

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_CONFIDENCE_CUT` | `b70-serve` with DFlash 2: Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next | per model: on for Qwen4-35B-A3B and Qwen3.8-Flash-Next, off for Qwen3.8-27B | `on` or `off`: verify only the drafts whose expected gain covers their cost. The output is the same either way |
| `B70_SPEC_LOOKUP_ROWS` | prompt lookup with MTP on one card | `64` | `16`, `32` or `64`: the most rows one verify step may use for a copied run |
| `B70_DFLASH_TREE` | `b70-decode --spec dflash` with DSpine on one card | on | `off` verifies a chain of drafts instead of a tree. The output is the same either way |
| `B70_FP32_OPS` | `--prefill-backend l0-int8` | per model | which operands of the int8 prompt pass are quantised from fp32 values: `all`, `none`, or a comma list of the names in `src/runtime/prefill/fp32_operands.h` |
| `B70_TP_I8_SUMS` | the prompt pass on two cards (`tp`) | per model: int8 rows on Qwen4-35B-A3B and Inkling 2 Mini with `--prefill-backend l0-int8` | how the two cards' partial results cross: `1` as int8 rows, `0` as bf16 rows |
| `B70_Q4_RESIDENT` | Qwen3.8-Flash-Next | the planner's choice | where the routed experts are placed: `all`, `none`, `random:<fraction>:<seed>` or `adversarial`, which puts the most used experts in host memory. The output is the same for every placement |
| `B70_CPU_EXPERTS_AVX2` | experts computed on the CPU | off | `1` uses the AVX2 code path on a CPU with AVX-512 |
| `B70_REQUIRE_GPU_LOCK` | every program that opens a card | off | for machines on which GPU jobs share a lock: opening a card fails unless `B70_GPU_LOCK_HELD` is set too, which the lock's wrapper does |
| `MUSE_W4A8` | `b70-decode` and `muse_golden_test`, Muse Glimmer 1.5 | `0` | `1` takes the `l0-int8` prompt pass when `--prefill-backend` is not on the command line |

## Scripts in `tools/`

The quantisation scripts are in the
[quantizer repository](https://github.com/urakozz/intel-arc-inference-server-quantizer).

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_DATA` | tests (at configure time), `tools/ocloc_cache.py`, `tools/oracle`, `tools/toolcall`, the quantizer's `tools/quantize/*.sh` | unset | the root of the reference data: reference outputs under `oracle-out/<model>/<set>/`, captures under `logs/` and `scratch/`, and quantised checkpoints. Without it the tests that need the data are skipped and the quantisation scripts stop |
| `ORACLE_MODEL` or `ORACLE_SNAP`, `ORACLE_THREADS`, `ORACLE_IMAGE`, `ORACLE_MEMORY`, `HF_CACHE`, `REPO_DIR` | `tools/oracle/run_in_container.sh`, `golden.sh`, `check.sh` | Qwen3.8-27B in the Hugging Face cache, all threads, the script's image, `64g`, `~/.cache/huggingface`, this tree | the reference run: the checkpoint (a cache directory, or a snapshot path, which wins), the CPU threads, the container image, its memory limit and the two mounts. `golden.sh` also reads `OUT_DIR`, `IDS_DIR` and `PROMPTS` |
| `B70_GPU_LOCK` | `tools/oracle/run_in_container.sh` | unset | a lock file that GPU jobs hold: a reference run above the 64 GB limit takes it exclusively |
| `B70_CPU_LOCK` | the quantizer's `tools/quantize/*.sh` | unset | a lock file that lets one CPU model job run at a time |
| `B70_CARD_RUN` | the quantizer's `tools/quantize/*.sh` | unset | a wrapper for GPU jobs, called as `<wrapper> <card> -- <command>`. Without it the job runs with `ZE_AFFINITY_MASK=<card>` |
| `B70_OCLOC_CACHE`, `B70_OCLOC_CACHE_DIR`, `B70_TRASH_DIR` | `tools/ocloc_cache.py` | `1`, `$B70_DATA/cache/ocloc` or `~/.cache/b70-ocloc`, `$B70_DATA/trash/<date>` | the cache of compiled kernels: `B70_OCLOC_CACHE=0` turns it off, `B70_OCLOC_CACHE_DIR` moves it, and `--prune` moves old entries to `B70_TRASH_DIR` |
| `B70_TRACE_DIR`, `B70_TEST_NAME` | `tools/test_launcher.sh` | unset | run each test under `strace` and keep its trace, environment and working directory in the directory, under the test's name |
| `B70_DECODE` | `tools/toolcall/engine_generate.sh` | `build/src/cli/b70-decode` | the `b70-decode` binary to run |
| `B70_SIM_I8_X`, `B70_SIM_I8_W`, `B70_SIM_I8_X_MOE`, `B70_SIM_I8_W_MOE` | `tools/oracle/int8_sim.py` | `tok`, `col`, the first two's values | how the int8 simulation scales activations and weights |

## Tests

The path of the checkpoint a test loads is a CMake option (`-DB70_TEST_SNAPSHOT`). A tie tolerance is how close two
candidates' scores may be before a test treats the choice between them as undetermined.

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_LONGCTX_TESTS` | `mtp_verify_{32k,128k}_test`, `mtp_gpu_{32k,128k}_test` | skipped | `1` runs the long-context tests |
| `B70_Q4_TIE_TOL`, `B70_Q4_SEL_TOL` | `qwen4exp_golden_test`, `qwen4exp_partial_test` | `1e-3` | the tie tolerances of the expert routing and of the sparse attention's block selection |
| `B70_Q4_EXPERT_CHECK` | `qwen4exp_tier_synth_test` | on | `off` skips the check of the expert blocks after loading |
| `B70_SNAPSHOT_DIR` | `template_test`, `prompt_order_test` | Qwen3.8-27B's snapshot | the snapshot whose chat template is rendered |
| `B70_Q4EXP_TOKENIZER_JSON`, `B70_INKLING2_TOKENIZER_JSON`, `B70_MUSE15_TOKENIZER_JSON` | the Qwen3.8-Flash-Next, Inkling 2 Mini and Muse Glimmer 1.5 tokenizer tests | the snapshot's file | the `tokenizer.json` to test |
| `B70_DUMP_FORCED`, `B70_FORCED_JUDGE`, `B70_FORCED_BF16` | the fp32 judge (`tests/golden/forced_judge.h`, `tests/server/spec_judge.h`) | unset | directories: where forced-token runs are written, the fp32 references, and the bf16 references ([14-golden-gate.md](14-golden-gate.md)) |
| `B70_MTP_JUDGE` | `mtp_head_test` | unset | the directory of the MTP head's fp32 references |
| `B70_SERVE_ARGS`, `B70_SERVE_WAIT_S`, `B70_SERVE_CLIENTS`, `B70_SERVE_DECODE_AFTER` | `golden_server_test` | unset, `300`, unset, unset | more `b70-serve` arguments; the seconds to wait for the server; the number of clients that send every prompt at once; `1` to compare the responses with `b70-decode` after the server stops |
| `B70_SPLIT_VERBOSE`, `B70_SPLIT_REFS` | `prefill_split_test` | unset | print the worst row per layer of each split; the fp32 and bf16 reference files, separated by a comma |
| `B70_TP_LAUNCHES` | `tp_dflash_test cost` | unset | print every launch's median time on each card |
| `B70_COPY_PINNED_*`, `B70_COPY_STRESS*` | `copy_test` | unset | sizes and durations of the pinned-memory and copy-engine stress runs, started by hand |
