#!/usr/bin/env python3
"""The session n-gram store's reference builder and query, in pure Python. It is the byte reference for the
engine's builder (the two produce identical files on the same sources); it is not the serving path.

  session_store.py vocab-id SNAPDIR          the store directory's id: the first 16 hex digits of the sha256 of
                                             the vocabulary (tokenizer.json's model.vocab plus added_tokens)
  session_store.py build --tokenizer SNAPDIR --out FILE [--recordings DIR]... [--ids-from DIR]...
                         [--tree DIR]... [--k N] [--buckets N]
  session_store.py query FILE --ids N,N,...  the store's answer for a committed tail (its last ids)

Sources, in this order: each --recordings DIR (a session-lookup/<id>/recordings directory: every *.ids file,
name order, every record one document), each --ids-from DIR (b70-serve --log-requests directories: the recorder's
cut applied, so the store holds what the server would have recorded), each --tree DIR (a git work tree: tracked
files only, < 1 MiB, no NUL in the first 8 KiB, each file one document, tokenized with SNAPDIR's tokenizer.json,
add_special_tokens False, working-tree contents).

The store file (little endian, every section 4 KiB aligned):
  header, 4096 bytes:
    [0:8]    magic "B70NGS01"
    [8:12]   u32 version = 1
    [12:16]  u32 k
    [16:32]  the vocabulary id, 16 ASCII hex digits
    [32:40]  u64 id_words: the u32 words of the ids section (boundary separators included)
    [40:48]  u64 bucket_count (a power of two, >= 1024)
    [48:56]  u64 ids_offset = 4096
    [56:64]  u64 buckets_offset = align4096(4096 + 4 * id_words)
    [64:96]  the sources' digest: 32 raw sha256 bytes over each recording file (b"rec\\0" + name + u64 size), each
             ids-from directory (b"ids\\0" + path + u64 file count), each tree in argument order (b"tree\\0" +
             absolute path + "\\0" + HEAD + for each tracked file in path order: relative path + u64 size + u64 mtime
             in whole seconds)
    [96:100] u32 build_day (days since 1970-01-01 UTC)
    [100:104] u32 dropped: entries an overflowing bucket dropped
    [104:108] u32 doc_count
  ids section at 4096: the corpus as u32, documents separated by 0xFFFFFFFF (no k-gram, match or continuation
  crosses one), oldest recording first, trees last.
  buckets section: bucket_count pages of 4096 bytes. Bucket b's page sits at buckets_offset + b * 4096 as 512
  slots of {u32 fingerprint, u32 position}; slots 0..n-1 hold the bucket's entries sorted by position ascending,
  slot 511 holds {u32 n, u32 0}. One entry per distinct k-gram (its most recent occurrence): bucket = the top bits
  of the k-gram's 64-bit hash times bucket_count, fingerprint = the hash's low 32 bits. A bucket keeps at most
  CAP entries, its most recent (largest position); the rest are dropped and counted.

The k-gram hash of ids x_0 .. x_{k-1}: h = 0; h = h * BASE + x_i (mod 2^64); then the murmur3 finalizer
(h ^= h >> 33; h *= 0xFF51AFD7ED558CCD; h ^= h >> 33), all mod 2^64. BASE = 0x9E3779B97F4A7C15 | 1.
bucket_count = the smallest power of two >= 1024 with bucket_count * CAP >= the number of distinct k-grams,
CAP = 409 (~80 % of a page's 512 slots).

query: the tail's last k ids hash to a bucket; the page's entries are scanned for the fingerprint, the k ids at
the entry's position are compared (no false positive survives), the match is extended backwards to 64 ids, and
up to 192 continuation ids are returned. The answer is the most recent occurrence of the exact k-gram.

A recording file (*.ids): a 4096-byte header ([0:8] "B70REC01", [8:12] u32 version = 1, [12:28] the vocabulary id
as 16 ASCII hex digits, [28:32] u32 start_day, [32:256] the model's name, NUL padded), then per recorded request
u32 n_prompt_new, u32 n_out, u32 day, then n_prompt_new + n_out u32 ids (the prompt from the cut - the longest
common prefix with the last 8 recorded requests less 64 ids - plus the output).
"""
import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

M64 = (1 << 64) - 1
BASE = 0x9E3779B97F4A7C15 | 1
CAP = 409                      # a bucket page's kept entries (~80 % of 512)
BOUNDARY = 0xFFFFFFFF
STORE_MAGIC = b"B70NGS01"
REC_MAGIC = b"B70REC01"
PAGE = 4096


def today_day():
    return int(time.time()) // 86400


def kgram_hash(ids):
    h = 0
    for x in ids:
        h = (h * BASE + x) & M64
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & M64
    h ^= h >> 33
    return h


def bucket_of(h, bucket_count):
    return (h * bucket_count) >> 64


def vocab_id(tokenizer_json):
    """The first 16 hex digits of the sha256 of the vocabulary: model.vocab (tokens in sorted-key order) plus
    added_tokens (sorted by id), each as u32 length + UTF-8 bytes + u32 id (added tokens also a u8 special)."""
    with open(tokenizer_json, "r", encoding="utf-8") as f:
        obj = json.load(f)
    vocab = obj["model"]["vocab"]
    added = obj.get("added_tokens", [])
    h = hashlib.sha256()
    for token in sorted(vocab.keys()):
        b = token.encode("utf-8")
        h.update(struct.pack("<II", len(b), vocab[token]))
        h.update(b)
    for a in sorted(added, key=lambda a: a["id"]):
        c = a["content"].encode("utf-8")
        h.update(struct.pack("<IIB", a["id"], len(c), 1 if a.get("special") else 0))
        h.update(c)
    return h.hexdigest()[:16]


def read_recording(path):
    """A recording file's documents: one id list per record."""
    data = Path(path).read_bytes()
    if len(data) < PAGE or data[:8] != REC_MAGIC:
        raise ValueError(f"{path}: not a recording file")
    version, = struct.unpack_from("<I", data, 8)
    if version != 1:
        raise ValueError(f"{path}: recording version {version}")
    docs = []
    off = PAGE
    while off + 12 <= len(data):
        n_prompt, n_out, _day = struct.unpack_from("<III", data, off)
        off += 12
        ids = list(struct.unpack_from(f"<{n_prompt + n_out}I", data, off))
        off += 4 * (n_prompt + n_out)
        docs.append(ids)
    return docs


def read_log_requests(dirpath, keep=8, context=64):
    """--log-requests directories with the recorder's cut applied: each request's prompt from its longest common
    prefix with the last `keep` requests' (prompt + output), less `context` ids, plus its output."""
    docs = []
    history = []
    for name in sorted(os.listdir(dirpath)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(dirpath, name), "r", encoding="utf-8") as f:
            rec = json.load(f)
        prompt, out = rec["prompt_ids"], rec["out_ids"]
        cut = 0
        for seq in history:
            n = 0
            while n < len(prompt) and n < len(seq) and prompt[n] == seq[n]:
                n += 1
            cut = max(cut, n)
        cut = max(0, cut - context)
        docs.append(list(prompt[cut:]) + list(out))
        history.append(list(prompt) + list(out))
        if len(history) > keep:
            history.pop(0)
    return docs


def git_lines(tree, *args):
    return subprocess.run(["git", "-C", tree, *args], capture_output=True, text=True,
                          check=True).stdout.splitlines()


def read_tree(tree, tokenizer):
    """A git work tree's tracked files as documents (working-tree contents, tokenized raw)."""
    files = sorted(git_lines(tree, "ls-files"))
    docs = []
    for rel in files:
        p = os.path.join(tree, rel)
        if os.path.getsize(p) >= 1 << 20:
            continue
        with open(p, "rb") as f:
            head = f.read(8192)
        if b"\0" in head:
            continue
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        docs.append(tokenizer.encode(text, add_special_tokens=False).ids)
    return docs, files


def tree_descriptor(tree, files):
    head = git_lines(tree, "rev-parse", "HEAD")[0]
    h = hashlib.sha256()
    h.update(b"tree\0" + os.path.abspath(tree).encode() + b"\0" + head.encode())
    for rel in files:
        st = os.stat(os.path.join(tree, rel))
        h.update(rel.encode() + struct.pack("<QQ", st.st_size, int(st.st_mtime)))
    return h.digest()


def next_bucket_count(distinct):
    n = 1024
    while n * CAP < distinct:
        n *= 2
    return n


def build(docs, vid, k, bucket_count=None):
    """The store file's bytes: header, ids section, buckets section."""
    corpus = []
    for doc in docs:
        if corpus:
            corpus.append(BOUNDARY)
        corpus.extend(doc)
    # One entry per distinct k-gram, its most recent occurrence (positions ascend, later wins).
    best = {}   # h -> (bucket, fingerprint, position)
    for pos in range(k - 1, len(corpus)):
        if BOUNDARY in corpus[pos - k + 1:pos + 1]:
            continue
        h = kgram_hash(corpus[pos - k + 1:pos + 1])
        best[h] = pos
    if bucket_count is None:
        bucket_count = next_bucket_count(len(best))
    buckets = [dict() for _ in range(bucket_count)]   # h -> (fingerprint, position)
    for h, pos in best.items():
        buckets[bucket_of(h, bucket_count)][h] = (h & 0xFFFFFFFF, pos)
    dropped = 0
    pages = bytearray(bucket_count * PAGE)
    for b, entries in enumerate(buckets):
        items = sorted(entries.values(), key=lambda e: e[1])
        if len(items) > CAP:   # keep the most recent, drop the oldest
            dropped += len(items) - CAP
            items = items[len(items) - CAP:]
        page = b * PAGE
        for i, (fp, pos) in enumerate(items):
            struct.pack_into("<II", pages, page + 8 * i, fp, pos)
        struct.pack_into("<II", pages, page + 8 * 511, len(items), 0)
    build_day = today_day()
    buckets_offset = (PAGE + 4 * len(corpus) + PAGE - 1) // PAGE * PAGE
    header = bytearray(PAGE)
    header[0:8] = STORE_MAGIC
    struct.pack_into("<II", header, 8, 1, k)
    header[16:32] = vid.encode("ascii")
    struct.pack_into("<QQQQ", header, 32, len(corpus), bucket_count, PAGE, buckets_offset)
    struct.pack_into("<III", header, 96, build_day, dropped, len(docs))
    ids_section = struct.pack(f"<{len(corpus)}I", *corpus) if corpus else b""
    return bytes(header) + ids_section + b"\0" * (buckets_offset - PAGE - len(ids_section)) + bytes(pages), \
        {"id_words": len(corpus), "bucket_count": bucket_count, "dropped": dropped, "docs": len(docs),
         "build_day": build_day, "k": k, "vocab_id": vid}


def sources_digest(recording_files, ids_dirs, trees):
    h = hashlib.sha256()
    for path in recording_files:
        h.update(b"rec\0" + os.path.basename(path).encode() + struct.pack("<Q", os.path.getsize(path)))
    for d in ids_dirs:
        n = sum(1 for f in os.listdir(d) if f.endswith(".json"))
        h.update(b"ids\0" + os.path.abspath(d).encode() + struct.pack("<Q", n))
    for tree, files in trees:
        h.update(tree_descriptor(tree, files))
    return h.digest()


def write_store(out_path, docs, vid, k, digest, bucket_count=None):
    blob, stats = build(docs, vid, k, bucket_count)
    blob = bytearray(blob)
    blob[64:96] = digest
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, out_path)
    return stats


def load_store(path):
    data = Path(path).read_bytes()
    if len(data) < PAGE or data[:8] != STORE_MAGIC:
        raise ValueError(f"{path}: not a store file")
    version, k = struct.unpack_from("<II", data, 8)
    if version != 1:
        raise ValueError(f"{path}: store version {version}")
    vid = data[16:32].decode("ascii")
    id_words, bucket_count, ids_off, buckets_off = struct.unpack_from("<QQQQ", data, 32)
    digest = data[64:96]
    build_day, dropped, doc_count = struct.unpack_from("<III", data, 96)
    corpus = list(struct.unpack_from(f"<{id_words}I", data, ids_off)) if id_words else []
    return {"data": data, "k": k, "vid": vid, "id_words": id_words, "bucket_count": bucket_count,
            "buckets_off": buckets_off, "digest": digest, "build_day": build_day, "dropped": dropped,
            "doc_count": doc_count, "corpus": corpus}


def query(store, tail):
    """The store's answer for a committed tail: the most recent occurrence of the tail's last k ids, the match
    extended backwards to 64, up to 192 continuation ids. None when the k-gram is not in the store."""
    k, corpus, data = store["k"], store["corpus"], store["data"]
    if len(tail) < k:
        return None
    h = kgram_hash(tail[-k:])
    b = bucket_of(h, store["bucket_count"])
    page = store["buckets_off"] + b * PAGE
    n, = struct.unpack_from("<I", data, page + 8 * 511)
    fp = h & 0xFFFFFFFF
    for i in range(n):
        efp, pos = struct.unpack_from("<II", data, page + 8 * i)
        if efp != fp:
            continue
        if corpus[pos - k + 1:pos + 1] != tail[-k:]:
            continue   # a fingerprint collision: no false positive survives
        # the document's start: the first boundary at or before the k-gram's first id
        start = 0
        for j in range(pos - k + 1, -1, -1):
            if corpus[j] == BOUNDARY:
                start = j + 1
                break
        m = k
        while m < 64 and m < len(tail) and pos - m >= start and corpus[pos - m] == tail[len(tail) - 1 - m]:
            m += 1
        cont = []
        p = pos + 1
        while len(cont) < 192 and p < len(corpus) and corpus[p] != BOUNDARY:
            cont.append(corpus[p])
            p += 1
        return {"match": m, "position": pos, "continuation": cont}
    return None


def main(argv):
    ap = argparse.ArgumentParser(description="the session n-gram store's reference builder and query")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vocab-id")
    v.add_argument("snapshot_dir")
    b = sub.add_parser("build")
    b.add_argument("--tokenizer", required=True, help="the model snapshot directory (its tokenizer.json)")
    b.add_argument("--out", required=True)
    b.add_argument("--recordings", action="append", default=[])
    b.add_argument("--ids-from", action="append", default=[])
    b.add_argument("--tree", action="append", default=[])
    b.add_argument("--k", type=int, default=12)
    b.add_argument("--buckets", type=int, default=None)
    q = sub.add_parser("query")
    q.add_argument("store")
    q.add_argument("--ids", required=True, help="comma-separated committed ids (the tail)")
    args = ap.parse_args(argv)

    if args.cmd == "vocab-id":
        print(vocab_id(os.path.join(args.snapshot_dir, "tokenizer.json")))
        return 0
    if args.cmd == "query":
        store = load_store(args.store)
        tail = [int(x) for x in args.ids.split(",") if x != ""]
        ans = query(store, tail)
        print(json.dumps(ans))
        return 0

    snap = args.tokenizer
    vid = vocab_id(os.path.join(snap, "tokenizer.json"))
    docs = []
    recording_files = []
    for d in args.recordings:
        for name in sorted(os.listdir(d)):
            if name.endswith(".ids"):
                p = os.path.join(d, name)
                recording_files.append(p)
                docs.extend(read_recording(p))
    ids_dirs = []
    for d in args.ids_from:
        ids_dirs.append(d)
        docs.extend(read_log_requests(d))
    trees = []
    if args.tree:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(snap, "tokenizer.json"))
        for t in args.tree:
            td, files = read_tree(t, tok)
            trees.append((t, files))
            docs.extend(td)
    digest = sources_digest(recording_files, ids_dirs, trees)
    stats = write_store(args.out, docs, vid, args.k, digest, args.buckets)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
