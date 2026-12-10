# Notability MCP

A self-hosted library for importing, searching, and authoring Notability notes. It renders and transcribes backups locally and generates editable ink from mixed English and LaTeX through MCP.

```sh
install -d -m 700 library
test -e library/notability-mcp.toml || install -m 600 docs/examples/notability-mcp.toml library/notability-mcp.toml
test -e library/cubecl.toml || install -m 600 docs/examples/cubecl.toml library/cubecl.toml
nix run .#notability-mcp -- init
```

Put backups in `library/notability/` and run `nix run .#notability-ingest -- run --local`. The Apple Silicon MCP build uses Metal. The separate Linux trainer uses ROCm and exports portable models to `library/ml/`.

The [mdBook source](docs/src/SUMMARY.md) covers the [workspace and library](docs/src/structure.md), [MCP and handwriting](docs/src/mcp.md), [macOS ingestion](docs/src/ingestion.md), and [training and model transfer](docs/src/training.md).


### Local audio transcription

Uploads and recordings embedded in notes use the same Rust `notability-transcription`
crate and local Apple Silicon MLX worker. Cohere Transcribe 2.0 BF16 is the default;
Qwen3-ASR-1.7B is selectable. See [setup](docs/src/ingestion.md) and the
[MCP audio tools](docs/src/mcp.md#standalone-audio-transcription).
