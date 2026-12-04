# Handwriting models

This Cargo workspace contains [DiffMath](diffmath/README.md) for mathematical ink and [Scrawler](scrawler/README.md) for English handwriting. Both use Burn. The top-level Nix flake provides the shared development shell and ROCm environment.

## Scrawler

From this directory, pass one crop per sample. Repeat `--reference` for multiple samples of the same handwriting.

```sh
cargo run --release -p scrawler -- generate \
  --text 'Meet me at the library.' \
  --reference /path/to/sample-1.jpg \
  --reference /path/to/sample-2.png \
  --output scrawler-output
```

The same arguments work with `nix run .#scrawler -- generate` (CPU) and `nix run .#scrawler-rocm -- generate` (AMD GPU). Scrawler writes an ordered trajectory to `strokes.json` and a vector preview to `line.svg`.

## DiffMath

Run the existing commands from `diffmath/` so the local config, datasets, and runs resolve as before.

```sh
cd diffmath
nix run .#pipeline -- model dit resume runs/YOUR-RUN
```
