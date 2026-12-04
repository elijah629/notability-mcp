"""Exercise the real migration command against a synthetic legacy library."""
from pathlib import Path
import sqlite3
import subprocess
import tempfile

script = Path(__file__).with_name("migrate-library.sh")
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve() / "library"
    files = {
        "Raw/School/Assignment.note": b"native",
        "Processed/School/Assignment.note/note.md": b"transcript",
        "Training/data/mathwriting/mathwriting-2024.tgz": b"archive",
        "Training/data/mathwriting/prepared-abc.sqlite": b"prepared",
        "Training/data/.cache/union-abc.sqlite": b"union",
        "Training/runs/dit-test/latest.safetensors": b"checkpoint",
        "Training/runs/dit-test/optimizer.safetensors": b"optimizer",
        "Models/scrawler/writer.safetensors": b"writer",
        "Models/styles/sample.jpg": b"reference",
        "Models/.cache/huggingface/source.pt": b"download",
        "Generated/old/document.note": b"generated",
        "Training/diffmath.toml": b'[data]\ndataset_dir = "data"\n',
        "notability-mcp.toml": b'[ingest]\nocr_cli = "State/bin/notability-ocr"\n',
    }
    for name, content in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    (root / "State").mkdir()
    with sqlite3.connect(root / "State/state.sqlite3") as db:
        db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
        db.execute("INSERT INTO metadata VALUES('identity',?)",
                   (f"folders-v1\n{root/'Raw'}\n{root/'Processed'}",))
    subprocess.run(["sh", str(script), str(root)], check=True)
    subprocess.run(["sh", str(script), str(root)], check=True)
    expected = {
        "notability/School/Assignment.note": b"native",
        "processed/School/Assignment.note/note.md": b"transcript",
        "ml/diffmath/data/mathwriting/mathwriting-2024.tgz": b"archive",
        "ml/diffmath/prepared/mathwriting/prepared-abc.sqlite": b"prepared",
        "ml/diffmath/prepared/unions/union-abc.sqlite": b"union",
        "ml/diffmath/runs/dit-test/latest.safetensors": b"checkpoint",
        "ml/diffmath/runs/dit-test/optimizer.safetensors": b"optimizer",
        "ml/scrawler/writer.safetensors": b"writer",
        "ml/scrawler/styles/sample.jpg": b"reference",
        "ml/scrawler/download-cache/huggingface/source.pt": b"download",
        "authoring/legacy-exports/old/document.note": b"generated",
    }
    for name, content in expected.items():
        assert (root / name).read_bytes() == content, name
    assert not (root / "ml/models").exists()
    assert not (root / "ml/downloads").exists()
    assert (root / "ml/diffmath/diffmath.toml").read_text().count('prepared_dir = "prepared"') == 1
    assert '"state/bin/notability-ocr"' in (root / "notability-mcp.toml").read_text()
    with sqlite3.connect(root / "state/state.sqlite3") as db:
        assert db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0] == f"folders-v1\n{root/'notability'}\n{root/'processed'}"
    # Exercise the intermediate layout from the previous migration.
    newer = Path(tmp) / "intermediate"
    for name,content in {
        "ml/models/scrawler/writer.safetensors": b"writer",
        "ml/models/diffmath/math.safetensors": b"math",
        "ml/downloads/scrawler/scrawler-downloads/writer.pt": b"source",
        "ml/downloads/scrawler/diffink/dit_epoch_1.pt": b"obsolete",
    }.items():
        path = newer / name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content)
    subprocess.run(["sh",str(script),str(newer),"--remove-diffink"],check=True)
    assert (newer/"ml/scrawler/writer.pt").read_bytes()==b"source"
    assert (newer/"ml/scrawler/writer.safetensors").read_bytes()==b"writer"
    assert (newer/"ml/diffmath/math.safetensors").read_bytes()==b"math"
    assert not list(newer.rglob("diffink"))
    print("Migration preserves all test inputs and is idempotent.")
