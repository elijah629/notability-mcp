"""Shared, version-1 raw trajectory interchange. No third-party dependencies."""
import gzip
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

def local(tag):
    return tag.rsplit("}", 1)[-1]

def inkml(raw, labels):
    root = ET.fromstring(raw)
    annotations = {e.get("type"): (e.text or "").strip()
                   for e in root if local(e.tag) == "annotation"}
    latex = next((annotations[k] for k in labels if annotations.get(k)), None)
    if not latex:
        raise ValueError("missing expression label")
    strokes = []
    for trace in root.iter():
        if local(trace.tag) != "trace":
            continue
        points = []
        for sample in (trace.text or "").split(","):
            fields = sample.split()
            if not fields:
                continue
            # Absolute XY channels only; fail rather than silently misdecode differential InkML.
            p = [float(fields[0]), float(fields[1])]
            if not points or p != points[-1]:
                points.append(p)
        if points:
            strokes.append(points)
    return latex, strokes

def record(id_, latex, strokes, split=None):
    if not isinstance(latex, str) or not latex.strip() or not strokes:
        raise ValueError("empty ink or label")
    if not all(s and all(len(p) == 2 and all(math.isfinite(v) for v in p) for p in s) for s in strokes):
        raise ValueError("invalid coordinates")
    return {"id": str(id_), "latex": latex.strip(), "strokes": strokes, "split": split}

def convert(name, records, root="data"):
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "ink.jsonl.gz"
    fd, temp = tempfile.mkstemp(prefix=".ink-", dir=folder)
    count = 0
    splits = {}
    try:
        with os.fdopen(fd, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=3, mtime=0) as compressed:
            for row in records:
                compressed.write((json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8"))
                count += 1
                split = row.get("split") or "unassigned"
                splits[split] = splits.get(split, 0) + 1
                if count % 10000 == 0:
                    print(f"{name}: {count:,} records", file=sys.stderr)
        if not count:
            raise ValueError(f"{name}: no records converted")
        os.replace(temp, output)
        print(f"{output}: {count:,} records | " + " | ".join(f"{name}: {n:,}" for name, n in sorted(splits.items())))
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def args(name, filename):
    import argparse
    parser = argparse.ArgumentParser(description=f"Convert {name} into <root>/{name}/ink.jsonl.gz")
    parser.add_argument("archive", nargs="?", help="override the source archive")
    parser.add_argument("--root", default="data", help="dataset root (default: data)")
    options = parser.parse_args()
    if options.archive is None:
        options.archive = Path(options.root) / name / filename
    return options

def report(name, rejected):
    if rejected:
        print(f"{name}: skipped {rejected:,} invalid/unlabeled records", file=sys.stderr)
