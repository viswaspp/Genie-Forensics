import collections
import csv
import os
import sys

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "data/v0.3/manifest.csv")))
by = collections.defaultdict(list)
for r in rows:
    by[r["sha256"]].append(r)
dups = {k: v for k, v in by.items() if len({r["split"] for r in v}) > 1}
print("sha with cross-split duplicates:", len(dups))
print("rows involved:", sum(len(v) for v in dups.values()))
for k, v in list(dups.items())[:5]:
    print(k[:12])
    for r in v:
        print(
            "   ",
            r["split"],
            "label",r["label"],
            r["family"] or "-",
            r["payload_bits"],
            r["strength"],
            r["cover_source"],
            r["cover_id"],
            os.path.basename(r["path"]),
        )
