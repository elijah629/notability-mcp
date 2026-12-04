# Scrawler

Inference-only Rust runner for [Scrawler-open](https://github.com/Levos06/Scrawler-open). It uses the released English-capable writer, duration planner, style encoder, English recognizer, photo tracer, and ink restorer. The CPU backend uses Burn Flex. The ROCm build uses Burn and CubeCL.

## Weights

The workspace checkout has the prepared weights under `scrawler/weights/`. For a fresh checkout, install Python packages `torch`, `safetensors`, and `huggingface_hub`, then run:

```sh
python3 scrawler/prepare_weights.py
```

Python is used to fetch and convert the six pinned checkpoints. Generation and tracing run entirely in Rust. `--weights PATH` or `SCRAWLER_WEIGHTS` selects another prepared directory.

The [checkpoint license](weights/LICENSE-WEIGHTS) applies. The English-capable writer weights are limited to non-commercial research use, and the photo models have additional [training-data terms](TRAINING_DATA.md).

## Generate English handwriting

```sh
cargo run --release -p scrawler -- generate \
  --text 'Meet me at the library.' \
  --reference /path/to/sample-1.jpg --reference-text 'optional sample transcription' \
  --reference /path/to/sample-2.png \
  --output scrawler-output
```

Provide each photo as a crop of one handwritten line with dark ink on a light background. PNG, JPEG, and WebP are accepted. Transcriptions are optional. With several crops, the runner pools style embeddings and conditions on strokes from all samples. Use `--text-file` for multiline output, one entered line per output line. The English vocabulary covers ASCII letters, numbers, and common punctuation. `--help` lists sampling options.

Use `nix run .#scrawler -- generate ...` for CPU or `nix run .#scrawler-rocm -- generate ...` for ROCm. From the Nix shell the equivalent Cargo GPU command is:

```sh
cargo run --release -p scrawler --no-default-features --features rocm -- generate --help
```

## Reuse traces

```sh
cargo run --release -p scrawler -- trace \
  --reference /path/to/sample.jpg --output traced
cargo run --release -p scrawler -- generate \
  --reference-strokes traced/strokes.json --text 'Hello again'
```

Each output line in `strokes.json` has the requested `text` and ordered `strokes`. Each stroke is an ordered array of `[x, y]` points, with a pen lift between strokes. A generated line also contains the recognizer's character error rate for the selected candidate. Trace coordinates use source-image pixels. Generated coordinates use Scrawler's normalized handwriting units. `line.svg` previews the same points.
