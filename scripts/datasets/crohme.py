"""Convert online CROHME 2023 InkML; never ingest the PNG/offline channels."""
from pathlib import PurePosixPath
from zipfile import ZipFile
from common import args, convert, inkml, record, report

def rows(archive):
    rejected = 0
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            path = PurePosixPath(name)
            if path.suffix.lower() != ".inkml":
                continue
            parts = [p.lower() for p in path.parts]
            if "inkml" not in parts:
                continue
            split = next((p for p in parts[parts.index("inkml") + 1:] if p in ("train", "val", "valid", "validation", "test")), None)
            if not split:
                continue
            try:
                latex, strokes = inkml(z.read(name), ("normalizedLabel", "truth", "label", "latex"))
                yield record(name, latex, strokes, split)
            except (ValueError, IndexError, KeyError, SyntaxError):
                rejected += 1
    report("crohme", rejected)

if __name__ == "__main__":
    opts = args("data/external/CROHME23.zip")
    convert("crohme", rows(opts.archive), opts.root)
