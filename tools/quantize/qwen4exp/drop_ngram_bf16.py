#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Drop the bf16 n-gram (PLE) table shards from an export once ple-int8/ is written.

    drop_ngram_bf16.py <export dir> [<ple-int8 dir> | --no-ple]

The int8 table is looked for at <export>/ple-int8 (Qwen4-35B-A3B) or the given directory (Flash-Next's
<export>-ple-int8); --no-ple for an export that takes its table from another (Flash-Next's int3 experts).

The engine reads the table only from ple-int8/ (src/loader/qwen4exp_repack.cc skips the shards by name),
and the bf16 shards are byte copies of the source checkpoint's (bf16_same.py), so shipping them adds
41 GB (Qwen4-35B-A3B; 102 GB Flash-Next) to every download for nothing. Every `...ple.ple_embedding.ngram_embedding.*`
tensor leaves the export: a shard file holding only those is moved to <export>/../ngram-bf16-dropped/,
a mixed file is rewritten without them; model.safetensors.index.json follows. The layer constants
(`ple_embedding.layer_multipliers`, `ngram_heads_*`) stay. Run again, it finds nothing and changes nothing.
"""
import json
import os
import shutil
import sys

from safetensors import safe_open
from safetensors.torch import save_file

KEY = "ple.ple_embedding.ngram_embedding."


def main():
    ex = sys.argv[1]
    ple = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ex, "ple-int8")
    if ple != "--no-ple" and not os.path.isdir(ple):
        sys.exit(f"drop_ngram_bf16: {ple} is missing - run the ple stage first")
    idx_path = os.path.join(ex, "model.safetensors.index.json")
    idx = json.load(open(idx_path))
    wm = idx["weight_map"]
    files = {}
    for k, f in wm.items():
        files.setdefault(f, [[], []])[KEY in k].append(k)
    gone = os.path.join(os.path.dirname(os.path.abspath(ex)), "ngram-bf16-dropped")
    n = 0
    for f, (keep, drop) in sorted(files.items()):
        if not drop:
            continue
        p = os.path.join(ex, f)
        if not keep:
            os.makedirs(gone, exist_ok=True)
            shutil.move(p, os.path.join(gone, f))
            print(f"  {f}: {len(drop)} n-gram shards, file moved to {gone}")
        else:
            with safe_open(p, "pt") as s:
                meta = s.metadata()
                t = {k: s.get_tensor(k) for k in keep}
            save_file(t, p + ".tmp", metadata=meta)
            os.replace(p + ".tmp", p)
            print(f"  {f}: {len(drop)} n-gram shards dropped, {len(keep)} tensors kept")
        for k in drop:
            del wm[k]
        n += len(drop)
    idx.setdefault("metadata", {}).pop("total_size", None)
    with open(idx_path + ".tmp", "w") as o:
        json.dump(idx, o, indent=2)
    os.replace(idx_path + ".tmp", idx_path)
    print(f"drop_ngram_bf16: {n} n-gram tensors dropped from {ex}")


if __name__ == "__main__":
    main()
