"""Tests for benchy_n.py's record analysis and table on fake server records (no server, no GPU).

    python3 tools/bench/test_benchy_n.py
"""
import argparse
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchy_n  # noqa: E402
from benchy_n import benchy_cmd, benchy_tg, load_records, record_tps, run_stats, split_runs, table  # noqa: E402

PROMPT = list(range(6145))   # a benchmark prompt (--pp 2048 --depth 4096)


def write_record(d, name, **kw):
    rec = {"endpoint": "/v1/completions", "prompt_ids": PROMPT, "out_ids": list(range(128)),
           "t_start": 0.0, "t_first_token": 1.0, "t_end": 2.0, "request": {}, "response_text": ""}
    rec.update(kw)
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        json.dump(rec, f)


def make_log_dir(d):
    """A --log-requests directory of one llama-benchy run at concurrency 1 and one at 4 (plus llama-benchy's
    warm-up request, whose prompt is short)."""
    write_record(d, "000001.json", prompt_ids=list(range(12)), out_ids=[0],   # warm-up: left out
                 t_start=99.0, t_first_token=99.1, t_end=99.2)
    # concurrency 1: one request, 127 ids in 1.27 s = 100 t/s
    write_record(d, "000002.json", t_start=100.0, t_first_token=102.0, t_end=103.27)
    # concurrency 4: four requests sent together (starts within a second of each other), first tokens 3-6 s in,
    # ends staggered; 50 / 61.06 / 38.84 / 100 t/s each
    write_record(d, "000003.json", t_start=200.0, t_first_token=203.0, t_end=205.54)
    write_record(d, "000004.json", t_start=200.2, t_first_token=204.0, t_end=206.08)
    write_record(d, "000005.json", t_start=200.4, t_first_token=205.0, t_end=208.27)
    write_record(d, "000006.json", t_start=200.6, t_first_token=206.0, t_end=207.27)
    return d

# the concurrency-4 run's expected numbers, from its records
C4 = {"n": 4, "ids": 4 * 127, "total": 4 * 127 / (208.27 - 203.0),
      "req": [127 / 2.54, 127 / 2.08, 127 / 3.27, 127 / 1.27],
      "ttft": [3.0, 3.8, 4.6, 5.4], "phase": 206.0 - 200.0, "decode": 4 * 127 / (208.27 - 206.0)}


class Records(unittest.TestCase):
    def test_load_filters_and_sorts(self):
        with tempfile.TemporaryDirectory() as d:
            make_log_dir(d)
            write_record(d, "000007.json", t_start=50.0)   # out of file-name order
            recs = load_records(d)
        self.assertEqual([r["t_start"] for r in recs], [50.0, 100.0, 200.0, 200.2, 200.4, 200.6])
        self.assertTrue(all(len(r["prompt_ids"]) == len(PROMPT) for r in recs))

    def test_split_runs(self):
        with tempfile.TemporaryDirectory() as d:
            make_log_dir(d)
            write_record(d, "000007.json", t_start=150.0)   # over a second after the 100.0 run: its own run
            runs = split_runs(load_records(d))
        self.assertEqual([len(r) for r in runs], [1, 1, 4])
        self.assertEqual([r[0]["t_start"] for r in runs], [100.0, 150.0, 200.0])

    def test_record_tps(self):
        with tempfile.TemporaryDirectory() as d:
            write_record(d, "000001.json", t_start=10.0, t_first_token=10.5, t_end=11.77)   # 127 ids in 1.27 s
            r = load_records(d, min_prompt=1)[0]
            self.assertTrue(math.isclose(record_tps(r), 100.0))
            # reasoning ids are still generated ids: llama-benchy's tg counts them, so all 200 are timed
            write_record(d, "000001.json", t_start=10.0, t_first_token=10.5, t_end=12.5,
                         out_ids=list(range(200)), reasoning_ids=50, t_reasoning_end=11.0)
            r = load_records(d, min_prompt=1)[0]
            self.assertTrue(math.isclose(record_tps(r), 199 / 2.0))


class Stats(unittest.TestCase):
    def test_run_stats(self):
        with tempfile.TemporaryDirectory() as d:
            make_log_dir(d)
            run = split_runs(load_records(d))[-1]
            s = run_stats(run)
        self.assertEqual(s["n"], C4["n"])
        self.assertTrue(math.isclose(s["total_tps"], C4["total"]))
        self.assertTrue(all(math.isclose(a, b) for a, b in zip(s["req_tps"], C4["req"])))
        self.assertTrue(all(math.isclose(a, b) for a, b in zip(s["ttft"], C4["ttft"])))
        self.assertTrue(math.isclose(s["prompt_phase"], C4["phase"]))
        self.assertTrue(math.isclose(s["decode_tps"], C4["decode"]))

    def test_single_request_run(self):
        with tempfile.TemporaryDirectory() as d:
            make_log_dir(d)
            s = run_stats(split_runs(load_records(d))[0])
        self.assertTrue(math.isclose(s["total_tps"], 100.0))   # one request: the total is its own t/s
        self.assertTrue(math.isclose(s["decode_tps"], 100.0))
        self.assertTrue(math.isclose(s["prompt_phase"], 2.0))


class Table(unittest.TestCase):
    def test_rows(self):
        with tempfile.TemporaryDirectory() as d:
            make_log_dir(d)
            runs = split_runs(load_records(d))   # the 1-request run, then the 4-request run
            out = table(runs).splitlines()
        self.assertEqual(out[0], "| concurrency | total t/s | llama-benchy tg, t/s | each request, t/s |"
                                 " first token mean / last, s | prompt phase, s |"
                                 " decode-only after all prompts, t/s |")
        self.assertEqual(out[2], "| 1 | 100.0 | - | 100.0 | 2.00 / 2.00 | 2.00 | 100.0 |")
        self.assertEqual(out[3], f"| 4 | {C4['total']:.1f} | - | "
                                 + " / ".join(f"{v:.1f}" for v in C4["req"])
                                 + f" | 4.20 / 5.40 | {C4['phase']:.2f} | {C4['decode']:.1f} |")

    def test_benchy_tg_column(self):
        benchy = {"benchmarks": [{"concurrency": 1, "tg_throughput": {"mean": 111.0}},
                                 {"concurrency": 4, "tg_throughput": {"mean": 222.0}}]}
        with tempfile.TemporaryDirectory() as d:
            make_log_dir(d)
            runs = split_runs(load_records(d))
            out = table(runs, benchy).splitlines()
        self.assertEqual(benchy_tg(benchy, 4), 222.0)
        self.assertIsNone(benchy_tg(benchy, 8))
        self.assertTrue(out[2].startswith("| 1 | 100.0 | 111.0 |"))
        self.assertTrue(out[3].startswith(f"| 4 | {C4['total']:.1f} | 222.0 |"))

    def test_analyze_main(self):
        with tempfile.TemporaryDirectory() as d:
            make_log_dir(d)
            bjson = os.path.join(d, "benchy.json")
            with open(bjson, "w", encoding="utf-8") as f:
                json.dump({"benchmarks": [{"concurrency": 4, "tg_throughput": {"mean": 222.0}}]}, f)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = benchy_n.main(["--analyze", d, "--benchy-json", bjson])
            lines = buf.getvalue().splitlines()
        self.assertEqual(rc, 0)
        self.assertEqual(len(lines), 2 + 2)   # header, separator, the 1- and the 4-request run (warm-up left out)
        self.assertTrue(lines[2].startswith("| 1 | 100.0 | - |"))
        self.assertTrue(lines[3].startswith(f"| 4 | {C4['total']:.1f} | 222.0 |"))

    def test_analyze_empty_dir_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                benchy_n.main(["--analyze", d])


class Command(unittest.TestCase):
    def test_benchy_cmd(self):
        ns = argparse.Namespace(
            benchy="llama-benchy", tokenizer="repo/id", pp=2048, tg=128, depth=4096, runs=1,
            concurrency=[1, 4])
        cmd = benchy_cmd(ns, "http://localhost:8000/", "/tmp/out/benchy.json")
        self.assertEqual(cmd[:2], ["llama-benchy", "--base-url"])
        self.assertIn("http://localhost:8000/v1", cmd)
        self.assertIn("repo/id", cmd)
        for flag in ("--no-cache", "--exact-tg", "--save-total-throughput-timeseries",
                     "--save-all-throughput-timeseries", "--format"):
            self.assertIn(flag, cmd)
        i = cmd.index("--concurrency")
        self.assertEqual(cmd[i + 1:i + 3], ["1", "4"])
        self.assertEqual(cmd[-1], "/tmp/out/benchy.json")
        self.assertIn("temperature=0", cmd)


if __name__ == "__main__":
    unittest.main()
