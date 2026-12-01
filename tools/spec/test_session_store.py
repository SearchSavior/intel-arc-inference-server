"""Tests for session_store.py: the reference builder's format, query against brute force, the overflow rule.

    python3 -I tools/spec/test_session_store.py   (or python3 -m pytest tools/spec)
"""
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import session_store as ss  # noqa: E402

TINY_TOKENIZER = {
    "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2, "\n": 3, "é": 4}},
    "added_tokens": [{"id": 100, "content": "<s>", "special": True},
                     {"id": 101, "content": "</s>", "special": True}],
}


def write_snapshot(dirpath):
    with open(os.path.join(dirpath, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(TINY_TOKENIZER, f)


def brute_force(corpus, k, tail):
    """The store's answer by scanning: the most recent occurrence of the tail's last k ids, the match extended
    backwards to 64 within its document, up to 192 continuation ids; boundaries never crossed."""
    if len(tail) < k:
        return None
    key = tail[-k:]
    pos = None
    for p in range(k - 1, len(corpus)):
        if ss.BOUNDARY in corpus[p - k + 1:p + 1]:
            continue
        if corpus[p - k + 1:p + 1] == key:
            pos = p   # ascending scan: the last one is the most recent
    if pos is None:
        return None
    start = 0
    for j in range(pos - k + 1, -1, -1):
        if corpus[j] == ss.BOUNDARY:
            start = j + 1
            break
    m = k
    while m < 64 and m < len(tail) and pos - m >= start and corpus[pos - m] == tail[len(tail) - 1 - m]:
        m += 1
    cont = []
    p = pos + 1
    while len(cont) < 192 and p < len(corpus) and corpus[p] != ss.BOUNDARY:
        cont.append(corpus[p])
        p += 1
    return {"match": m, "position": pos, "continuation": cont}


def build_corpus(docs):
    corpus = []
    for doc in docs:
        if corpus:
            corpus.append(ss.BOUNDARY)
        corpus.extend(doc)
    return corpus


def test_vocab_id_is_stable_and_sorted():
    with tempfile.TemporaryDirectory() as d:
        write_snapshot(d)
        vid = ss.vocab_id(os.path.join(d, "tokenizer.json"))
        assert len(vid) == 16 and all(c in "0123456789abcdef" for c in vid)
        assert vid == ss.vocab_id(os.path.join(d, "tokenizer.json"))
        # the canonical form hashes the vocabulary, not the whole file: a comment-level field cannot move it
        with open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8") as f:
            obj = dict(TINY_TOKENIZER)
            obj["normalizer"] = {"type": "NFC"}   # not part of the vocabulary
            json.dump(obj, f)
        assert ss.vocab_id(os.path.join(d, "tokenizer.json")) == vid


def test_query_equals_brute_force_on_a_tiny_corpus():
    # two documents with repeats, an overlapping run, and a shared suffix of different lengths
    doc1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 9, 8, 9, 5, 6, 7, 8, 20, 21, 22]
    doc2 = [8, 9, 8, 9, 8, 9, 30, 31, 1, 2, 3, 40, 41, 42, 43]
    docs = [doc1, doc2]
    k = 4
    corpus = build_corpus(docs)
    blob, stats = ss.build(docs, "0123456789abcdef", k)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "store.ngs")
        with open(path, "wb") as f:
            f.write(blob)
        store = ss.load_store(path)
    assert store["k"] == k and store["id_words"] == len(corpus) and store["doc_count"] == 2
    assert stats["dropped"] == 0
    # every tail of every document, plus some tails that match nothing
    tails = [doc[i:i + 12] for doc in docs for i in range(0, max(1, len(doc) - 11))]
    tails += [[9, 9, 9, 9], [100, 200, 300, 400], [1, 2], []]
    for tail in tails:
        assert ss.query(store, tail) == brute_force(corpus, k, tail), tail


def test_boundaries_are_never_crossed():
    docs = [[5, 6, 7, 8], [5, 6, 7, 8, 9]]
    k = 3
    corpus = build_corpus(docs)
    blob, _ = ss.build(docs, "0123456789abcdef", k)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "store.ngs")
        with open(path, "wb") as f:
            f.write(blob)
        store = ss.load_store(path)
    # the tail's last k ids occur at the end of both documents; the most recent (second) wins, and its
    # continuation is its own document's
    ans = ss.query(store, [1, 5, 6, 7, 8])
    assert ans == brute_force(corpus, k, [1, 5, 6, 7, 8])
    assert ans["continuation"] == [9]
    assert ss.query(store, [8, 5, 6]) is None   # spans the boundary: not a k-gram


def test_overflow_keeps_the_most_recent_entries():
    # 999 distinct k-grams forced into one bucket: 409 kept (the largest positions), 590 dropped
    k = 2
    doc = list(range(1000))
    docs = [doc]
    blob, stats = ss.build(docs, "0123456789abcdef", k, bucket_count=1)
    assert stats["bucket_count"] == 1
    assert stats["dropped"] == 999 - ss.CAP
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "store.ngs")
        with open(path, "wb") as f:
            f.write(blob)
        store = ss.load_store(path)
        assert store["dropped"] == stats["dropped"]
        n, = struct.unpack_from("<I", blob, store["buckets_off"] + 8 * 511)
        assert n == ss.CAP
        # the newest k-gram is still found, the oldest (dropped) one is not
        newest = ss.query(store, doc[-2:])
        assert newest is not None and newest["position"] == 999
        assert ss.query(store, doc[0:2]) is None


def test_recording_round_trip_and_cli_build_query():
    with tempfile.TemporaryDirectory() as d:
        snap = os.path.join(d, "snap")
        os.makedirs(snap)
        write_snapshot(snap)
        recdir = os.path.join(d, "recordings")
        os.makedirs(recdir)
        # one recording file: header + two records (a two-turn session)
        recs = [([1, 2, 3, 4], [5, 6]), ([1, 2, 3, 4, 5, 6, 7], [8, 9])]
        blob = bytearray(ss.PAGE)
        blob[0:8] = ss.REC_MAGIC
        struct.pack_into("<I", blob, 8, 1)
        blob[12:28] = b"0123456789abcdef"
        struct.pack_into("<I", blob, 28, 20000)
        blob[32:36] = b"qwen"
        body = bytearray()
        for prompt, out in recs:
            body += struct.pack("<III", len(prompt), len(out), 20001)
            body += struct.pack(f"<{len(prompt) + len(out)}I", *(prompt + out))
        with open(os.path.join(recdir, "20260101-000000-123.ids"), "wb") as f:
            f.write(bytes(blob) + bytes(body))
        out = os.path.join(d, "store.ngs")
        rc = ss.main(["build", "--tokenizer", snap, "--recordings", recdir, "--out", out, "--k", "2"])
        assert rc == 0
        store = ss.load_store(out)
        assert store["doc_count"] == 2 and store["k"] == 2
        assert store["vid"] == ss.vocab_id(os.path.join(snap, "tokenizer.json"))
        corpus = build_corpus([list(p) + list(o) for p, o in recs])
        assert store["corpus"] == corpus
        for tail in ([3, 4, 5], [6, 7, 8], [8, 9], [2, 3]):
            assert ss.query(store, tail) == brute_force(corpus, 2, tail), tail
        # the CLI query prints the same answer as JSON
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            ss.main(["query", out, "--ids", "6,7,8"])
        assert json.loads(buf.getvalue()) == ss.query(store, [6, 7, 8])


def test_log_requests_cut_matches_the_recorder():
    with tempfile.TemporaryDirectory() as d:
        reqs = [(list(range(100)), [500, 501]),
                (list(range(100)) + [500, 501, 900], [502])]
        for i, (p, o) in enumerate(reqs):
            with open(os.path.join(d, f"{i:06d}.json"), "w") as f:
                json.dump({"prompt_ids": p, "out_ids": o}, f)
        docs = ss.read_log_requests(d)
        # turn 2's prompt shares 102 ids with turn 1's prompt+output; less 64 of context: 38 new ids
        assert docs[0] == list(range(100)) + [500, 501]
        assert docs[1] == list(range(38, 100)) + [500, 501, 900, 502]


if __name__ == "__main__":
    test_vocab_id_is_stable_and_sorted()
    test_query_equals_brute_force_on_a_tiny_corpus()
    test_boundaries_are_never_crossed()
    test_overflow_keeps_the_most_recent_entries()
    test_recording_round_trip_and_cli_build_query()
    test_log_requests_cut_matches_the_recorder()
    print("test_session_store: ok")
