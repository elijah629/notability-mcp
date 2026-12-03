"""Convert original MathWriting archive, including synthetic ink and symbols."""
import tarfile
from pathlib import PurePosixPath
from common import args, convert, inkml, record, report

def rows(archive):
    rejected = 0
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() != ".inkml":
                continue
            split = path.parent.name.lower()
            if split not in ("train", "valid", "test", "synthetic", "symbols"):
                continue
            try:
                raw = tar.extractfile(member).read()
                latex, strokes = inkml(raw, ("label",) if split == "symbols" else ("normalizedLabel",))
                yield record(member.name, latex, strokes, split)
            except (ValueError, IndexError, KeyError, SyntaxError):
                rejected += 1
    report("mathwriting", rejected)

if __name__ == "__main__":
    opts = args("data/mathwriting-2024.tgz")
    convert("mathwriting", rows(opts.archive), opts.root)
