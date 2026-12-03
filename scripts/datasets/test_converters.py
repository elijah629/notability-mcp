"""Synthetic converter fixtures; run python3 -m unittest discover -s scripts/datasets."""
import csv
import gzip
import io
import json
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from pathlib import Path

import common
import mathwriting
import crohme
import hwrt

XML = b'<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="normalizedLabel">x</annotation><annotation type="truth">x</annotation><annotation type="label">x</annotation><trace>1 2, 3 4</trace></ink>'

def add(tar, name, raw):
    info = tarfile.TarInfo(name)
    info.size = len(raw)
    tar.addfile(info, io.BytesIO(raw))

class Converters(unittest.TestCase):
    def test_default_paths_follow_dataset_root(self):
        for name, filename in (("mathwriting", "mathwriting-2024.tgz"),
                               ("crohme23", "CROHME23.zip"),
                               ("hwrt", "HWRT-2015-01-28.tar")):
            with patch("sys.argv", ["converter"]):
                opts = common.args(name, filename)
                self.assertEqual(opts.archive, Path("data") / name / filename)
                self.assertEqual(opts.root, "data")
            with patch("sys.argv", ["converter", "--root", "other"]):
                opts = common.args(name, filename)
                self.assertEqual(opts.archive, Path("other") / name / filename)
            with patch("sys.argv", ["converter", "custom.zip"]):
                self.assertEqual(common.args(name, filename).archive, "custom.zip")

    def test_all_sources_have_identical_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mw = root / "mw.tgz"
            with tarfile.open(mw, "w:gz") as tar:
                add(tar, "train/1.inkml", XML)
                add(tar, "synthetic/2.inkml", XML)
                add(tar, "symbols/3.inkml", XML)
                add(tar, "valid/4.inkml", XML)
                add(tar, "test/5.inkml", XML)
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
            for name, converter, archive, expected_count in (
                ("mathwriting", mathwriting, mw, 4),
                ("crohme23", crohme, cr, 1),
                ("hwrt", hwrt, hw, 2),
            ):
                common.convert(name, converter.rows(archive), root)
                path = root / name / "ink.jsonl.gz"
                with gzip.open(path, "rt") as output:
                    records = [json.loads(line) for line in output]
                    self.assertEqual(len(records), expected_count)
                    self.assertTrue(all(record["split"] is None for record in records))
                    row = records[0]
                self.assertEqual(set(row), {"id", "latex", "strokes", "split"})
                self.assertEqual(row["latex"], "x")
                self.assertEqual(row["strokes"], [[ [1., 2.], [3., 4.] ]])
                self.assertIsNone(row["split"])

if __name__ == "__main__":
    unittest.main()
