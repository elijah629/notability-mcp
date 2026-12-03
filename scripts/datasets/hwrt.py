"""Convert the 2015 HWRT symbol archive (semicolon CSV with JSON-compatible YAML)."""
import ast
import csv
import io
import json
import sys
import tarfile
from pathlib import PurePosixPath
from common import args, convert, record, report

def table(tar, member):
    raw = tar.extractfile(member)
    return csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"), delimiter=";", quotechar="'")

def rows(archive):
    csv.field_size_limit(sys.maxsize)
    rejected = 0
    with tarfile.open(archive, "r:*") as tar:
        members = {PurePosixPath(m.name).name: m for m in tar.getmembers() if m.isfile()}
        labels = {r["symbol_id"]: r["latex"] for r in table(tar, members["symbols.csv"])}
        for filename, split in (("train-data.csv", "train_valid"), ("test-data.csv", "test")):
            for index, row in enumerate(table(tar, members[filename])):
                try:
                    try:
                        raw = json.loads(row["data"])
                    except json.JSONDecodeError:
                        raw = ast.literal_eval(row["data"])
                    strokes = [[[float(p["x"]), float(p["y"])] for p in s] for s in raw if s]
                    yield record(f"{filename}:{index}", labels[row["symbol_id"]], strokes, split)
                except (ValueError, TypeError, KeyError, IndexError, SyntaxError):
                    rejected += 1
    report("hwrt", rejected)

if __name__ == "__main__":
    opts = args("data/external/HWRT-2015-01-28.tar")
    convert("hwrt", rows(opts.archive), opts.root)
