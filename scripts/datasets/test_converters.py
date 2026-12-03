"""Synthetic converter fixtures; run python3 -m unittest discover -s scripts/datasets."""
import csv
import gzip
import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

import common
import mathwriting
import crohme
import hwrt

XML = b'<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="normalizedLabel">x</annotation><annotation type="truth">x</annotation><trace>1 2, 3 4</trace></ink>'

def add(tar, name, raw):
    info = tarfile.TarInfo(name)
    info.size = len(raw)
    tar.addfile(info, io.BytesIO(raw))

class Converters(unittest.TestCase):
    def test_all_sources_have_identical_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mw = root / "mw.tgz"
            with tarfile.open(mw, "w:gz") as tar:
                add(tar, "train/1.inkml", XML)
                add(tar, "synthetic/2.inkml", XML)
                add(tar, "symbols/3.inkml", XML)
            cr = root / "cr.zip"
            with zipfile.ZipFile(cr, "w") as archive:
                archive.writestr("INKML/train/1.inkml", XML)
            hw = root / "hw.tar"
            raw = json.dumps([[{"x": 1, "y": 2}, {"x": 3, "y": 4}]])
            def csv_bytes(header, row):
                buf = io.StringIO()
                writer = csv.writer(buf, delimiter=";", quotechar="'")
                writer.writerow(header)
                writer.writerow(row)
                return buf.getvalue().encode()
            with tarfile.open(hw, "w") as tar:
                add(tar, "symbols.csv", csv_bytes(["symbol_id", "latex"], ["1", "x"]))
                for name in ("train-data.csv", "test-data.csv"):
                    add(tar, name, csv_bytes(["symbol_id", "data"], ["1", raw]))
            for name, converter, archive, expected_split in (
                ("mathwriting", mathwriting, mw, "train"),
                ("crohme", crohme, cr, "train"),
                ("hwrt", hwrt, hw, "train_valid"),
            ):
                common.convert(name, converter.rows(archive), root)
                path = root / name / "ink.jsonl.gz"
                with gzip.open(path, "rt") as output:
                    row = json.loads(next(output))
                    if name == "mathwriting":
                        self.assertEqual(list(output), [])
                self.assertEqual(set(row), {"id", "latex", "strokes", "split"})
                self.assertEqual(row["latex"], "x")
                self.assertEqual(row["strokes"], [[ [1., 2.], [3., 4.] ]])
                self.assertEqual(row["split"], expected_split)

if __name__ == "__main__":
    unittest.main()
