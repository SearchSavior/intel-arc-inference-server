#!/usr/bin/env python3
"""llama-benchy at concurrency 1 and N against one b70-serve: the totals and each request's own times.

    python3 tools/bench/benchy_n.py --url http://localhost:8000 --tokenizer REPO --log-dir DIR [--out DIR]
        [--concurrency 1 4] [--pp 2048 --tg 128 --depth 4096 --runs 1]
    python3 tools/bench/benchy_n.py --model MODEL --tokenizer REPO --out DIR [--port 8016] [-- b70-serve flags...]
    python3 tools/bench/benchy_n.py --analyze LOG_DIR [--benchy-json FILE]

Runs llama-benchy once with --concurrency 1 N (--pp 2048 --tg 128 --depth 4096 --runs 1 --no-cache --exact-tg,
temperature 0): cold prompts, N requests sent together at concurrency N, one at a time at 1. The server must run
with --log-requests DIR (the --model form starts and stops one itself, with the flags after --). From the server's
records of the run (llama-benchy's warm-up request has a short prompt and is left out) it prints a table: per
concurrency the total t/s (the generated ids over the first request's first token to the last request's last id),
each request's own decode t/s, the first-token times (mean and last), the prompt phase (the first request's start to
the last first token) and the decode-only total after all prompts are in (the generated ids over the last first
token to the last end). When the llama-benchy result is there, the table also gives its tg row a concurrency.
--analyze LOG_DIR reprints the table from an existing run's records. Python's standard library only.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_bench import decode_tps  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MIN_PROMPT_IDS = 1000   # llama-benchy's warm-up request is a few ids; a benchmark prompt is --pp + --depth
RUN_GAP = 1.0           # seconds: a request starting this much after a run's first start belongs to the next run


def load_records(log_dir, min_prompt=MIN_PROMPT_IDS):
    """The server's request records (b70-serve --log-requests) with a benchmark-sized prompt, oldest first."""
    recs = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        if len(r.get("prompt_ids") or []) > min_prompt:
            recs.append(r)
    recs.sort(key=lambda r: r["t_start"])
    return recs


def split_runs(recs, gap=RUN_GAP):
    """Records split into runs: llama-benchy sends one concurrency's requests together, the next concurrency after
    them, so a start more than gap after the run's first start begins the next run."""
    runs, cur = [], []
    for r in recs:
        if cur and r["t_start"] - cur[0]["t_start"] > gap:
            runs.append(cur)
            cur = []
        cur.append(r)
    if cur:
        runs.append(cur)
    return runs


def record_tps(r):
    """A request's decode t/s from its record: (ids - 1) / (t_end - t_first_token); llama-benchy's tg figure counts
    every generated id, reasoning included."""
    return decode_tps(len(r["out_ids"]), r["t_first_token"], r["t_end"])


def run_stats(run):
    """One run's numbers from its records: the total t/s, each request's t/s, the first-token times, the prompt
    phase and the decode-only total after all prompts are in."""
    t0 = min(r["t_start"] for r in run)
    firsts = [r["t_first_token"] for r in run]
    ends = [r["t_end"] for r in run]
    ids = sum(len(r["out_ids"]) - 1 for r in run)
    last_first = max(firsts)
    return {"n": len(run),
            "total_tps": ids / (max(ends) - min(firsts)) if max(ends) > min(firsts) else None,
            "req_tps": [record_tps(r) for r in run],
            "ttft": [r["t_first_token"] - r["t_start"] for r in run],
            "prompt_phase": last_first - t0,
            "decode_tps": ids / (max(ends) - last_first) if max(ends) > last_first else None}


def fmt(v, nd=1):
    return "-" if v is None else f"{v:.{nd}f}"


def benchy_tg(benchy, n):
    """llama-benchy's tg t/s (mean over its runs) at concurrency n from its saved result, None when not there."""
    if not benchy:
        return None
    for b in benchy.get("benchmarks", []):
        if b.get("concurrency") == n:
            return b["tg_throughput"]["mean"]
    return None


def table(runs, benchy=None):
    """The table of one llama-benchy run at each concurrency, from the server's records; benchy is its saved JSON."""
    lines = ["| concurrency | total t/s | llama-benchy tg, t/s | each request, t/s | first token mean / last, s |"
             " prompt phase, s | decode-only after all prompts, t/s |",
             "|---:|---:|---:|---|---:|---:|---:|"]
    for run in runs:
        s = run_stats(run)
        lines.append("| " + " | ".join([
            str(s["n"]), fmt(s["total_tps"]), fmt(benchy_tg(benchy, s["n"])),
            " / ".join(fmt(v) for v in s["req_tps"]),
            f"{fmt(sum(s['ttft']) / len(s['ttft']), 2)} / {fmt(max(s['ttft']), 2)}",
            fmt(s["prompt_phase"], 2), fmt(s["decode_tps"])]) + " |")
    return "\n".join(lines)


def benchy_cmd(a, url, result_path):
    """The llama-benchy command: one run at each concurrency, cold prompts, greedy."""
    return [a.benchy, "--base-url", url.rstrip("/") + "/v1", "--tokenizer", a.tokenizer,
            "--pp", str(a.pp), "--tg", str(a.tg), "--depth", str(a.depth), "--runs", str(a.runs),
            "--no-cache", "--exact-tg", "--extra-body", "temperature=0",
            "--concurrency", *[str(c) for c in a.concurrency],
            "--save-total-throughput-timeseries", "--save-all-throughput-timeseries",
            "--format", "json", "--save-result", result_path]


def wait_health(url, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            time.sleep(1)
    return False


def start_server(a, out_dir):
    """b70-serve with --log-requests under out_dir; (process, url, log_dir, log file handle)."""
    log_dir = os.path.join(out_dir, "server-log")
    os.makedirs(log_dir, exist_ok=True)
    url = f"http://127.0.0.1:{a.port}"
    cmd = [a.serve_bin, a.model, "--host", "127.0.0.1", "--port", str(a.port),
           "--log-requests", log_dir] + a.serve_flags
    log = open(os.path.join(out_dir, "server.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    if not wait_health(url, a.wait):
        proc.terminate()
        log.close()
        raise SystemExit(f"benchy_n: the server did not answer /health within {a.wait:.0f} s; "
                         f"see {os.path.join(out_dir, 'server.log')}")
    return proc, url, log_dir, log


def run(a):
    out_dir = a.out or a.log_dir
    os.makedirs(out_dir, exist_ok=True)
    result = os.path.join(out_dir, "benchy.json")
    proc = log = None
    if a.url:
        url, log_dir = a.url, a.log_dir
    else:
        proc, url, log_dir, log = start_server(a, out_dir)
    try:
        with open(os.path.join(out_dir, "benchy.out"), "w", encoding="utf-8") as out:
            rc = subprocess.run(benchy_cmd(a, url, result), stdout=out, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            raise SystemExit(f"benchy_n: llama-benchy exited {rc}; see {os.path.join(out_dir, 'benchy.out')}")
        runs = split_runs(load_records(log_dir))
        if not runs:
            raise SystemExit(f"benchy_n: no benchmark-sized requests in {log_dir}")
        benchy = None
        if os.path.exists(result):
            with open(result, encoding="utf-8") as f:
                benchy = json.load(f)
        print(table(runs, benchy))
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=30)
        if log is not None:
            log.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", help="a running b70-serve; without it --model starts one")
    ap.add_argument("--model", help="start b70-serve on this model (with the flags after --)")
    ap.add_argument("--tokenizer", help="the model's repo id for llama-benchy")
    ap.add_argument("--log-dir", help="the server's --log-requests directory")
    ap.add_argument("--out", help="where the benchy result and a started server's logs go (default: --log-dir)")
    ap.add_argument("--port", type=int, default=8016, help="port for a started server")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--pp", type=int, default=2048)
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4096)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--benchy", default="llama-benchy", help="the llama-benchy binary")
    ap.add_argument("--serve-bin", default=os.path.join(ROOT, "build", "src", "cli", "b70-serve"))
    ap.add_argument("--wait", type=float, default=1500, help="seconds to wait for a started server's /health")
    ap.add_argument("--analyze", metavar="LOG_DIR", help="reprint the table from an existing run's records")
    ap.add_argument("--benchy-json", help="a saved llama-benchy result, for its tg rows")
    ap.add_argument("serve_flags", nargs=argparse.REMAINDER, help="after --: b70-serve flags for a started server")
    a = ap.parse_args(argv)
    if a.serve_flags and a.serve_flags[0] == "--":
        a.serve_flags = a.serve_flags[1:]
    if a.analyze:
        benchy = None
        if a.benchy_json:
            with open(a.benchy_json, encoding="utf-8") as f:
                benchy = json.load(f)
        runs = split_runs(load_records(a.analyze))
        if not runs:
            ap.error(f"no benchmark-sized requests in {a.analyze}")
        print(table(runs, benchy))
        return 0
    if not a.tokenizer:
        ap.error("--tokenizer is required")
    if a.url:
        if not a.log_dir:
            ap.error("--url needs --log-dir (the running server's --log-requests directory)")
    elif not (a.model and a.out):
        ap.error("without --url, give --model and --out to start a server")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
