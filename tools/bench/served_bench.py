#!/usr/bin/env python3
"""The README's code, prose and tool-call speeds, measured against a running b70-serve (stdlib only).

    python3 tools/bench/served_bench.py [--url http://localhost:8000] [--max-tokens 256] [--only NAME,...]
        [--server-log DIR] [--out requests.jsonl] [--concurrency N] [--temperature T]
    python3 tools/bench/served_bench.py --table requests.jsonl

Sends the committed prompts one request at a time as /v1/chat/completions, greedy (temperature 0), thinking off,
after one warm-up request that is not counted:
  code, prose  the chat tasks of tests/golden/bench/manifest.json (five of each, every one with a natural answer
               longer than 256 ids), each asked for exactly --max-tokens ids (ignore_eos)
  tool calls   the 36 conversations of tests/golden/toolcall/manifest.json (messages and tools), each ending at the
               model's own end of answer (at most --max-tokens ids): a tool call is a few dozen ids, and the ids a
               forced continuation would add after it are not an answer anyone reads
A request's speed is decode only: (ids - 1) / (time of the last id - time of the first id); the prompt is not in it.
It times the answer, what an agent reads: a model that reasons even with thinking off (Inkling 2 Mini at its lowest
effort opens with a reasoning block) is timed over the ids after its reasoning, (ids - reasoning ids) / (time of the
last id - time of the last reasoning id), the reasoning ids from usage.completion_tokens_details.reasoning_tokens.
Such a request is sent again with max_tokens raised by its reasoning ids (greedy: the same reasoning), so a code or
prose answer is --max-tokens ids long and a tool call is not cut by the reasoning, and that request is timed; when
the reasoning filled the first request, a request of up to REASONING_LIMIT ids that stops at the end of the answer
first finds how long the reasoning is. Where a resend reasons longer than before (two cards' `tp` can part greedy runs
of one prompt) it is sent again with room for the longer reasoning, at most three resends; such an answer may run
past --max-tokens ids.
An answer of fewer than MIN_TIMED_IDS ids is too short to time (a few ids are one or two steps, all jitter): its
line says so and the table leaves it out and says how many were left out.
By default the client times the stream: the server sends the first frame with `choices` with the first id and the
finish frame after the last. --server-log DIR reads the two times from the server's own record of the request
instead (b70-serve --log-requests DIR, on the same machine); the README's numbers are taken that way, and the
line of each request then also gives the stream's figure.
An answer whose text is largely a repeat of itself (more than REPEAT_LIMIT of its 16-token windows already appeared
earlier in it) is a loop, not work a user would read: it is printed with a warning and left out of the table, which
says how many were left out. A speculative proposer accepts a loop almost whole, so one loop would inflate a figure.
--concurrency N sends N copies of the set together, a server serving several requests at once (b70-serve
--max-num-seqs): N clients, each walking the set in order on its own, so N requests are in flight for the whole run;
each request's speed is its own as above, and the table adds the total - every request's answer ids over the run's
wall time (its first request sent to its last answer's end), what the server gives all its clients together.
--temperature T samples (T > 0, the request's seed its copy and prompt index) instead of the greedy run.
Prints one line a request, then the table: code, prose and tool calls each as the geometric mean over its requests
with the slowest and fastest request in brackets. --out writes one JSON line a request (with its answer's text and
its reasoning's); --table
prints the table again from such a file.
"""
import argparse
import threading
import glob
import json
import math
import os
import re
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SETS = ("code", "prose", "toolcall")
REPEAT_N = 16        # tokens a window (a word or one punctuation mark each)
REPEAT_LIMIT = 0.3   # share of an answer's windows seen earlier in it above which the answer is a loop: on Ornith
                     # and Qwen3.8-27B the code and prose answers read 0.00, tool calls that loop 0.32-0.88
MIN_TIMED_IDS = 8    # answers shorter than this are not timed
REASONING_LIMIT = 8192   # the most reasoning ids a request is let write before its answer


def load_prompts(root):
    """[(set, name, body without the sampling fields)]"""
    out = []
    for sub, manifest_name in (("bench", lambda e: e), ("toolcall", lambda e: e["name"])):
        d = os.path.join(root, "tests", "golden", sub)
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            names = [manifest_name(e) for e in json.load(f)]
        for n in names:
            with open(os.path.join(d, n + ".json"), encoding="utf-8") as f:
                sc = json.load(f)
            body = {"messages": sc["messages"],
                    "chat_template_kwargs": {"enable_thinking": bool(sc.get("enable_thinking", False))}}
            if sc.get("tools"):
                body["tools"] = sc["tools"]
            out.append((sc.get("set", "toolcall"), n, body))
    return out


def repeated_share(text, n=REPEAT_N):
    """Share of the text's n-token windows (a token is a word or one punctuation mark) that already appeared earlier
    in it: about 0 for prose, a few tenths for code or tool calls, near 1 for one chunk repeated to the end."""
    t = re.findall(r"\w+|[^\w\s]", text)
    if len(t) <= n:
        return 0.0
    seen = set()
    rep = 0
    for i in range(len(t) - n + 1):
        w = tuple(t[i:i + n])
        rep += w in seen
        seen.add(w)
    return rep / (len(t) - n + 1)


def stream_times(lines, clock):
    """{first: time of the first frame with choices, last: time of the finish frame, ids: completion ids from the
    usage frame, reasoning_ids: its completion_tokens_details.reasoning_tokens (0 when absent), reasoning_end: time of
    the last frame with reasoning, finish: finish_reason, text: the answer's text (content and tool-call names and
    arguments as streamed), reasoning: the reasoning's text} of a server-sent event stream given as an iterable of
    byte lines; clock() is read as each line arrives."""
    first = last = reasoning_end = finish = None
    ids = None
    reasoning_ids = 0
    text, reasoning = [], []
    for raw in lines:
        t = clock()
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        frame = json.loads(data)
        if "error" in frame:
            raise ValueError(f"the server answered an error: {frame['error']}")
        if frame.get("usage"):
            ids = frame["usage"].get("completion_tokens")
            reasoning_ids = (frame["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        for ch in frame.get("choices") or []:
            if first is None:
                first = t
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
                reasoning_end = t
            text.append(delta.get("content") or "")
            for call in delta.get("tool_calls") or []:
                fn = call.get("function") or {}
                text += [fn.get("name") or "", fn.get("arguments") or ""]
            if ch.get("finish_reason"):
                last = t
                finish = ch["finish_reason"]
    return {"first": first, "last": last, "ids": ids, "reasoning_ids": reasoning_ids, "reasoning_end": reasoning_end,
            "finish": finish, "text": "".join(text), "reasoning": "".join(reasoning)}


def decode_tps(ids, first, last):
    return (ids - 1) / (last - first) if ids and ids > 1 and first is not None and last is not None and last > first \
        else None


def answer_tps(ids, reasoning_ids, first, last, reasoning_end):
    """Decode t/s of the answer: decode_tps without reasoning, else (ids - reasoning ids) / (last - reasoning_end)."""
    if not reasoning_ids:
        return decode_tps(ids, first, last)
    n = (ids or 0) - reasoning_ids
    return n / (last - reasoning_end) if n > 0 and reasoning_end is not None and last is not None and \
        last > reasoning_end else None


def server_record_tps(path):
    """Decode t/s of the answer from one b70-serve --log-requests record: (ids - 1) / (t_end - t_first_token), or
    after reasoning (ids - reasoning_ids) / (t_end - t_reasoning_end)."""
    with open(path, encoding="utf-8") as f:
        lg = json.load(f)
    return answer_tps(len(lg["out_ids"]), lg.get("reasoning_ids", 0), lg["t_first_token"], lg["t_end"],
                      lg.get("t_reasoning_end"))


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def too_short(ids):
    return ids is not None and ids < MIN_TIMED_IDS


def summary(records):
    """{set: (geomean, slowest, fastest, n) or None, ...} for code, prose and toolcall, "looped": {set: answers left
    out as loops} and "short": {set: answers left out as too short to time}, from records with set, gen_tps,
    repeated and completion_tokens; records of other sets are ignored."""
    tps = {n: [] for n in SETS}
    looped = {n: 0 for n in SETS}
    short = {n: 0 for n in SETS}
    for r in records:
        if r["set"] not in tps:
            continue
        if r.get("repeated", 0) > REPEAT_LIMIT:
            looped[r["set"]] += 1
        elif too_short(r.get("completion_tokens")):
            short[r["set"]] += 1
        elif r.get("gen_tps"):
            tps[r["set"]].append(r["gen_tps"])
    out = {n: (geomean(v), min(v), max(v), len(v)) if v else None for n, v in tps.items()}
    out["looped"] = looped
    out["short"] = short
    return out


def total_tps(records, wall):
    """Every request's answer ids over the wall time of a run of several requests at once."""
    ids = sum(r.get("completion_tokens") or 0 for r in records)
    return ids / wall if wall > 0 else None


def table(records, wall=None, concurrency=1):
    s = summary(records)
    cell = lambda t: "-" if t is None else f"{t[0]:.1f} ({t[1]:.1f}-{t[2]:.1f}, {t[3]} requests)"   # noqa: E731
    lines = ["| code | prose | tool calls |", "|---:|---:|---:|", "| " + " | ".join(cell(s[n]) for n in SETS) + " |"]
    if concurrency > 1 and wall:
        ids = sum(r.get("completion_tokens") or 0 for r in records)
        lines.append(f"total: {concurrency} requests at once, {ids} answer ids in {wall:.1f} s = "
                     f"{total_tps(records, wall):.1f} t/s")
    if any(s["looped"].values()):
        lines.append("left out as loops: " + ", ".join(f"{n} {s['looped'][n]}" for n in SETS))
    if any(s["short"].values()):
        lines.append(f"left out as too short to time (under {MIN_TIMED_IDS} ids): "
                     + ", ".join(f"{n} {s['short'][n]}" for n in SETS))
    return "\n".join(lines)


def post_json(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_stream(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return stream_times(r, time.monotonic)


def request_body(model, sname, extra, max_tokens, temperature=0.0, seed=None):
    """The request: code and prose run to max_tokens past the end of answer, tool calls stop at it."""
    b = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
         "stream": True, "stream_options": {"include_usage": True}}
    if temperature > 0 and seed is not None:
        b["seed"] = seed
    if sname != "toolcall":
        b["ignore_eos"] = True
    b.update(extra)
    return b


def run(a):
    prompts = load_prompts(a.root)
    if a.only:
        keep = set(a.only.split(","))
        prompts = [p for p in prompts if p[1] in keep]
    base = a.url.rstrip("/")
    with urllib.request.urlopen(base + "/v1/models", timeout=a.timeout) as r:
        model = json.loads(r.read().decode("utf-8"))["data"][0]["id"]

    url = base + "/v1/chat/completions"
    post_stream(url, request_body(model, prompts[0][0], prompts[0][2], 16), a.timeout)   # warm-up: the first request after a load pays once
    n = max(1, a.concurrency)
    lock = threading.Lock()
    copies = [[] for _ in range(n)]
    start = time.monotonic()

    def walk(copy):
        for i, (sname, name, extra) in enumerate(prompts):
            rec = one(a, url, model, sname, name, extra, copy, i, lock)
            copies[copy].append(rec)

    if n == 1:
        walk(0)
    else:
        threads = [threading.Thread(target=walk, args=(c,)) for c in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    wall = time.monotonic() - start
    records = [r for c in copies for r in c]
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
    print(table(records, wall, n))
    return 0 if len(records) == n * len(prompts) and all(r["gen_tps"] or too_short(r["completion_tokens"])
                                                          for r in records) else 1


def one(a, url, model, sname, name, extra, copy, index, lock):
    """One request of the set (its reasoning resent as the module comment says); its record, its line printed."""
    before = set(glob.glob(os.path.join(a.server_log, "*.json"))) if a.server_log else set()
    body = request_body(model, sname, extra, a.max_tokens, a.temperature, 1000 * copy + index)
    s = post_stream(url, body, a.timeout)
    r, probed = s["reasoning_ids"], False
    for _ in range(3):   # the answer's ids after the reasoning
        if not r or not (s["finish"] == "length" and (sname == "toolcall" or s["ids"] - r < a.max_tokens)):
            break
        if r == s["ids"] and probed:   # cut inside a longer reasoning than the probe's: on two cards `tp` the
            r *= 2                     # halves' sums can part greedy runs of one prompt; ask for more
        elif r == s["ids"]:   # the answer did not begin: how long is the reasoning?
            probe = dict(body, max_tokens=REASONING_LIMIT)
            probe.pop("ignore_eos", None)
            r, probed = post_stream(url, probe, a.timeout)["reasoning_ids"], True
        if r >= REASONING_LIMIT:
            print(f"{sname}/{name}: its reasoning ran past {REASONING_LIMIT} ids", flush=True)
            break
        body["max_tokens"] = a.max_tokens + r
        s = post_stream(url, body, a.timeout)
        r = s["reasoning_ids"]
    ids = None if s["ids"] is None else s["ids"] - s["reasoning_ids"]
    share = repeated_share(s["text"])
    rec = {"set": sname, "name": name, "completion_tokens": ids, "reasoning_ids": s["reasoning_ids"],
           "stream_tps": answer_tps(s["ids"], s["reasoning_ids"], s["first"], s["last"], s["reasoning_end"]),
           "repeated": round(share, 3), "text": s["text"], "reasoning": s["reasoning"]}
    if a.concurrency > 1:
        rec["copy"] = copy
    rec["gen_tps"] = rec["stream_tps"]
    if a.server_log:   # (one request at a time: the newest record is this request's)
        new = sorted(set(glob.glob(os.path.join(a.server_log, "*.json"))) - before)
        rec["gen_tps"] = server_record_tps(new[-1]) if new else None
    fmt = lambda v: "-" if v is None else f"{v:.1f}"   # noqa: E731
    with lock:
        print(("" if a.concurrency <= 1 else f"[{copy}] ") + f"{sname}/{name}: {ids} ids"
              + (f" after {s['reasoning_ids']} reasoning ids" if s["reasoning_ids"] else "")
              + f", {fmt(rec['gen_tps'])} t/s"
              + (f" (the stream's times: {fmt(rec['stream_tps'])})" if a.server_log else "")
              + f", repeated {share:.2f}"
              + (f", too short to time (under {MIN_TIMED_IDS} ids), left out of the table" if too_short(ids) else ""),
              flush=True)
        if share > REPEAT_LIMIT:
            print(f"warning: {sname}/{name} repeats itself ({share:.0%} of its {REPEAT_N}-token windows appeared "
                  f"earlier), left out of the table:\n{s['text']}", flush=True)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--only", help="comma list of prompt names to keep (code-lru, prose-story, t1_define-box, ...)")
    ap.add_argument("--server-log", help="b70-serve's --log-requests directory: time each request by its record")
    ap.add_argument("--out", help="write one JSON line a request here")
    ap.add_argument("--table", metavar="FILE", help="print the table from a file --out wrote, then stop")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--concurrency", type=int, default=1, help="N copies of the set sent together (N clients)")
    ap.add_argument("--temperature", type=float, default=0.0, help="sample at T (a seed a request) instead of greedy")
    ap.add_argument("--root", default=ROOT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.server_log and a.concurrency > 1:
        ap.error("--server-log times one request at a time; with --concurrency the stream's times are the requests'")
    if a.table:
        with open(a.table, encoding="utf-8") as f:
            print(table([json.loads(line) for line in f if line.strip()]))
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
