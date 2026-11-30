"""MathWriting tar stream to an indexed, resumably consumable training corpus."""
from array import array
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import sqlite3
import sys
import tarfile
import tempfile
from collections import Counter
from contextlib import closing
import xml.etree.ElementTree as ET

from .relast import encode, parse, symbol_count

SCHEMA = 2
SPLITS = ("train", "valid", "test", "synthetic", "symbols")
TRAIN_SPLITS = frozenset(("train", "synthetic", "symbols"))
INKML = "{http://www.w3.org/2003/InkML}"


def read_ink(stream, label_type="normalizedLabel"):
    root = ET.parse(stream).getroot()
    label = next((element.text for element in root.iter(INKML + "annotation")
                  if element.get("type") == label_type and element.text), None)
    if not label:
        raise ValueError(f"missing {label_type}")
    strokes = []
    for trace in root.iter(INKML + "trace"):
        points = []
        for point in (trace.text or "").split(","):
            fields = point.split(maxsplit=2)
            if not fields:
                continue
            x, y = map(float, fields[:2])
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("nonfinite coordinate")
            if not points or points[-1] != (x, y):
                points.append((x, y))
        if points:
            strokes.append(points)
    if not strokes:
        raise ValueError("empty ink")
    return label, strokes


def pack_ink(strokes, budget):
    xmin = min(x for stroke in strokes for x, _ in stroke)
    xmax = max(x for stroke in strokes for x, _ in stroke)
    ymin = min(y for stroke in strokes for _, y in stroke)
    ymax = max(y for stroke in strokes for _, y in stroke)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    scale = max(xmax - xmin, ymax - ymin, 1e-6) / 2
    arcs = []
    for stroke in strokes:
        cumulative = [0.0]
        for a, b in zip(stroke, stroke[1:]):
            cumulative.append(cumulative[-1] + math.dist(a, b))
        arcs.append(cumulative)
    minimum = sum(1 + (arc[-1] > 0) for arc in arcs)
    if minimum > budget:
        raise ValueError("point budget cannot preserve all stroke endpoints")
    desired = [min(63, max(0, math.ceil(arc[-1] / scale / 0.022) - 1))
               for arc in arcs]
    density = min(1, (budget - minimum) / max(1, sum(desired)))
    packed = array("f")
    for stroke, arc, extra in zip(strokes, arcs, desired):
        intervals = 0 if arc[-1] == 0 else 1 + int(extra * density)
        segment = 0
        for i in range(intervals + 1):
            if not intervals:
                x, y = stroke[0]
            else:
                distance = arc[-1] * i / intervals
                while segment + 1 < len(arc) - 1 and arc[segment + 1] < distance:
                    segment += 1
                t = (distance - arc[segment]) / (arc[segment + 1] - arc[segment])
                a, b = stroke[segment:segment + 2]
                x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
            packed.extend(((x - cx) / scale, (y - cy) / scale, float(i == 0)))
    if sys.byteorder != "little":
        packed.byteswap()
    return len(packed) // 3, packed.tobytes()


def prepare(archive, output, splits, limit, max_points, max_tokens):
    archive, output = Path(archive), Path(output)
    if not archive.is_file():
        raise ValueError(f"MathWriting archive is missing: {archive}")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mathwriting-", dir=output.parent) as directory:
        temporary = Path(directory) / "corpus.sqlite"
        summary = _build(archive, temporary, set(splits), limit, max_points, max_tokens)
        # Hard linking atomically publishes in the same filesystem without overwriting.
        os.link(temporary, output)
    return summary


def _build(archive, output, splits, limit, max_points, max_tokens):
    seen, accepted, rejected = Counter(), Counter(), Counter()
    frequencies = {name: Counter() for name in splits if name in TRAIN_SPLITS}
    rejection_examples = {}
    digest = hashlib.sha256()
    rows = []
    db = sqlite3.connect(output)
    try:
        db.executescript("""
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            CREATE TABLE ink (
                id INTEGER PRIMARY KEY, sample TEXT NOT NULL, split TEXT NOT NULL,
                latex TEXT NOT NULL, points INTEGER NOT NULL, xy BLOB NOT NULL,
                graph TEXT NOT NULL, symbols INTEGER NOT NULL, UNIQUE(split, sample)
            );
            CREATE TABLE metadata (document TEXT NOT NULL);
        """)
        with tarfile.open(archive, mode="r|gz", bufsize=1024 * 1024) as stream:
            for member in stream:
                path = PurePosixPath(member.name)
                split = path.parent.name
                if not member.isfile() or path.suffix != ".inkml" or split not in splits:
                    continue
                if limit is not None and accepted[split] >= limit:
                    continue
                seen[split] += 1
                try:
                    with stream.extractfile(member) as source:
                        latex, strokes = read_ink(source, "label" if split == "symbols" else "normalizedLabel")
                    graph = parse(latex)
                    if len(graph) > max_tokens:
                        raise ValueError("graph exceeds token budget")
                    points, xy = pack_ink(strokes, max_points)
                except (ValueError, ET.ParseError) as error:
                    reason = str(error)
                    rejected[split] += 1
                    if len(rejection_examples) < 16:
                        rejection_examples.setdefault(reason, str(path))
                    continue
                count = symbol_count(graph)
                serialized = json.dumps(graph, separators=(",", ":"), ensure_ascii=False)
                row = (path.stem, split, latex, points, xy, serialized, count)
                rows.append(row)
                digest.update(json.dumps([path.stem, split, latex, points, serialized]).encode())
                digest.update(xy)
                accepted[split] += 1
                if split in TRAIN_SPLITS:
                    frequencies[split].update(symbol for symbol, *_ in graph)
                if len(rows) == 1024:
                    db.executemany("INSERT INTO ink VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)", rows)
                    rows.clear()
                if accepted.total() % 10000 == 0:
                    print(f"prepared {dict(accepted)}; skipped {dict(rejected)}", file=sys.stderr, flush=True)
                if limit is not None and all(accepted[name] >= limit for name in splits):
                    break
        if not any(frequencies.values()) or any(not accepted[name] for name in splits):
            raise ValueError(f"Missing requested MathWriting rows or training vocabulary: {dict(accepted)}")
        db.executemany("INSERT INTO ink VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)", rows)
        db.execute("CREATE INDEX ink_split ON ink(split, points, id)")
        summary = dict(schema=SCHEMA, fingerprint=digest.hexdigest(), archive=archive.name,
                       max_points=max_points, max_tokens=max_tokens, limit=limit,
                       frequencies=frequencies, seen=dict(seen), accepted=dict(accepted),
                       rejected=dict(rejected), rejection_examples=rejection_examples)
        db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(summary),))
        db.commit()
        return summary
    finally:
        db.close()


def connect(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Prepared corpus is missing: {path}. Run diffmath prepare first.")
    return sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)


def metadata(path):
    with closing(connect(path)) as db:
        row = db.execute("SELECT document FROM metadata").fetchone()
    if row is None:
        raise ValueError("Corpus metadata is missing")
    result = json.loads(row[0])
    if result.get("schema") != SCHEMA:
        raise ValueError("Corpus schema differs. Prepare a new database.")
    return result


class BatchSource:
    def __init__(self, path, splits, batch_size, seed, vocabulary):
        self.db = connect(path)
        placeholders = ",".join("?" for _ in splits)
        self.ids = [row[0] for row in self.db.execute(
            f"SELECT id FROM ink WHERE split IN ({placeholders}) ORDER BY points, id", splits)]
        if not self.ids:
            self.db.close()
            raise ValueError(f"No prepared rows for {', '.join(splits)}")
        self.vocabulary = vocabulary
        self.size, self.seed = batch_size, seed
        self.batches = math.ceil(len(self.ids) / batch_size)
        self.epoch = None

    def close(self):
        self.db.close()

    def batch(self, step, device, shuffled=True):
        import torch

        epoch, offset = divmod(step, self.batches)
        if self.epoch != (epoch, shuffled):
            if shuffled:
                rng = random.Random(self.seed + epoch)
                ids = []
                chunk = self.size * 32
                for start in range(0, len(self.ids), chunk):
                    bucket = self.ids[start:start + chunk]
                    rng.shuffle(bucket)
                    ids.extend(bucket)
            else:
                ids = self.ids
            self.plan = [ids[i:i + self.size] for i in range(0, len(ids), self.size)]
            if shuffled:
                rng.shuffle(self.plan)
            self.epoch = (epoch, shuffled)
        group = self.plan[offset]
        placeholders = ",".join("?" for _ in group)
        rows = {row[0]: row[1:] for row in self.db.execute(
            f"SELECT id, points, xy, graph, symbols FROM ink WHERE id IN ({placeholders})", group)}
        max_points = (max(row[0] for row in rows.values()) + 3) // 4 * 4
        graphs = {key: encode(json.loads(row[2]), self.vocabulary) for key, row in rows.items()}
        max_graph = max(map(len, graphs.values()))
        ink = torch.zeros(len(group), max_points, 4)
        tree = torch.zeros(len(group), max_graph, 4, dtype=torch.long)
        counts = torch.zeros(len(group), dtype=torch.long)
        for i, key in enumerate(group):
            n, xy, _, count = rows[key]
            counts[i] = count
            values = array("f")
            values.frombytes(xy)
            if sys.byteorder != "little":
                values.byteswap()
            ink[i, :n, :3] = torch.frombuffer(values, dtype=torch.float32).view(n, 3)
            ink[i, :n, 3] = 1
            tree[i, :len(graphs[key])] = torch.tensor(graphs[key])
        return ink.to(device), tree.to(device), counts.to(device)
