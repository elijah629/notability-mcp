# Legacy Python converters (deprecated)

Built-in datasets now use the native Rust importer: `nix develop -c cargo run --release --locked -- import --sets mathwriting,crohme23,hwrt`. It directly creates binary SQLite databases from archives, excluding synthetic and artificial ink. These scripts remain only for backwards-compatible custom JSONL inputs.

# Dataset interchange (v1)

All converters write data/<name>/ink.jsonl.gz, one UTF-8 JSON object per line:

    {"id":"source-stable-id","latex":"x^2","strokes":[[[10,20],[11,21]],[[4,7]]],"split":null}

Coordinates are raw absolute XY in chronological stroke order. Keep labels in LaTeX. Do not normalize, tokenize, pad or resample here; Rust does that once using the active config. Converters pool all human records (including MathWriting isolated symbols) and emit null split. Rust ignores old source split hints except synthetic, which it excludes. It assigns approximately 90% train, 5% validation, and 5% test using the hash of the packed trajectory, so identical normalized ink cannot cross splits even when labels differ. Exact packed ink+graph duplicates are deduplicated across selected sets. Official splits are intentionally not preserved; do not claim official benchmark performance or unbiased evaluation of a checkpoint previously trained on any of the pooled data. All source files and outputs remain ignored by Git.

From the repository root:

    python3 scripts/datasets/mathwriting.py
    python3 scripts/datasets/crohme.py
    python3 scripts/datasets/hwrt.py

Default sources: `data/mathwriting/mathwriting-2024.tgz`, `data/crohme23/CROHME23.zip`, and `data/hwrt/HWRT-2015-01-28.tar`. Each writes `ink.jsonl.gz` next to its default source. An optional archive path overrides the input; `--root` relocates the dataset root and default archive path together. Use `--sets mathwriting,crohme23,hwrt` (`crohme` is an alias). The Rust union is content-addressed and cached under data/.cache; it is rebuilt automatically when a selected input or preparation setting changes. The old MathWriting database is untouched.

Source formats: https://github.com/google-research/google-research/tree/master/mathwriting ; https://zenodo.org/records/8428035 ; https://www.martin-thoma.de/write-math/data/ .
