"""Convert only the human-written MathWriting expression splits."""
import tarfile
from pathlib import PurePosixPath
from common import args, convert, inkml, record, report

def rows(archive):
    rejected = 0
    skipped = {"synthetic": 0, "symbols": 0}
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() != ".inkml":
                continue
            split = path.parent.name.lower()
            if split in skipped:
                skipped[split] += 1
                continue
            if split not in ("train", "valid", "test"):
                continue
            try:
                raw = tar.extractfile(member).read()
                latex, strokes = inkml(raw, ("normalizedLabel",))
                yield record(member.name, latex, strokes, split)
            except (ValueError, IndexError, KeyError, SyntaxError):
                rejected += 1
    report("mathwriting", rejected)
    print(f"mathwriting: excluded {skipped['synthetic']:,} synthetic inks and {skipped['symbols']:,} isolated symbols")

if __name__ == "__main__":
    opts = args("data/mathwriting-2024.tgz")
    convert("mathwriting", rows(opts.archive), opts.root)
