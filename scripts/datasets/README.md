# Dataset interchange (v1)

All converters write data/datasets/<name>/ink.jsonl.gz, one UTF-8 JSON object per line:

    {"id":"source-stable-id","latex":"x^2","strokes":[[[10,20],[11,21]],[[4,7]]],"split":"train"}

Coordinates are raw absolute XY in chronological stroke order. Keep labels in LaTeX. Do not normalize, tokenize, pad or resample here; Rust does that once using the active config. Optional split: train, valid, test, train_valid (deterministically derive 5% validation), symbols, or null (deterministic 90/5/5). Synthetic records are excluded by Rust even if present in an older conversion. MathWriting uses only human train/valid/test; its isolated symbols are excluded from the expression corpus. Official held-out splits are preserved. Exact packed ink+graph duplicates are deduplicated across the selected sets, with held-out priority. All source files and outputs remain ignored by Git.

From the repository root:

    python3 scripts/datasets/mathwriting.py
    python3 scripts/datasets/crohme.py
    python3 scripts/datasets/hwrt.py

Each accepts an optional archive path and --root. The Rust union is content-addressed and cached under data/datasets/.cache; it is rebuilt automatically when a selected input or preparation setting changes. The old MathWriting database is untouched.

Source formats: https://github.com/google-research/google-research/tree/master/mathwriting ; https://zenodo.org/records/8428035 ; https://www.martin-thoma.de/write-math/data/ .
