"""Pool all real MathWriting expressions and isolated symbols; exclude synthetic ink."""
import tarfile
from pathlib import PurePosixPath
from common import args, convert, inkml, record, report

def rows(archive):
    rejected = 0
    synthetic = 0
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() != ".inkml":
                continue
            split = path.parent.name.lower()
            if split == "synthetic" or "synthetic" in (p.lower() for p in path.parts):
                synthetic += 1
                continue
            if split not in ("train", "valid", "test", "symbols"):
                continue
            try:
                raw = tar.extractfile(member).read()
                latex, strokes = inkml(raw, ("label", "normalizedLabel") if split == "symbols" else ("normalizedLabel",))
                yield record(member.name, latex, strokes)
            except (ValueError, IndexError, KeyError, SyntaxError):
                rejected += 1
    report("mathwriting", rejected)
    print(f"mathwriting: excluded {synthetic:,} synthetic inks; all human source splits pooled")

if __name__ == "__main__":
    opts = args("mathwriting", "mathwriting-2024.tgz")
    convert("mathwriting", rows(opts.archive), opts.root)
