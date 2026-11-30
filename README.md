# Notability

One local agent skill for editable Notability documents, whole-page previews, native text and LaTeX, and personal handwriting experiments.

[Install](INSTALL.md) · [Object specification](skills/notability-form-latex/references/native-notes.md) · [Training](skills/notability-form-latex/references/handwriting.md) · [Research archive](docs/research/README.md)

```sh
nix run .#install
nix run . -- make --spec /absolute/document.json --out /absolute/new.note
nix run . -- view /absolute/new.note --out /absolute/new-view
```

The default flake app is `notability`. Its Rust handwriting pipeline runs on the CPU and trains only when invoked. A trained local model is required for `handwriting` and `handwritten_latex`. Original notes, review records and model weights stay private.

The prior Rust engine, approved m027 ZIP, and PDF workflows remain available through the [legacy commands](INSTALL.md#legacy-workflows).
