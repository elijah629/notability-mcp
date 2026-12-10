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


### Transcribe a standalone recording

Enable `[mcp.transcription]` in the MCP config and point `model` to an existing
whisper.cpp GGML model. Use a multilingual model (e.g. `ggml-small.bin`) for
automatic language detection. The server requires FFmpeg and `whisper-cli`;
it does not upload audio to a transcription provider or write a note. To
also offer Parakeet, configure `parakeet_cli` and prepare the existing
Notability Parakeet model directory on the host with `notability-parakeet
--prepare` (`NOTABILITY_MODELS_DIR` should point to the library's `ml`
directory). The existing note-ingest transcription is unchanged.
`default_backend` defaults to `whisper`; requests can override it.

- **MCP**: `transcribe_audio` takes one file attachment fetched from the
  configured `mcp.upload_hosts` list, plus optional `backend` (`whisper` or `parakeet`).
- **HTTPS mode**: `POST /transcribe?backend=parakeet` accepts file bytes directly using the
  same OAuth bearer token as MCP. Use a token with `notes:write` for either
  entry point (stdio is trusted locally).
- Both entry points return `engine`, detected `language` when available, `text`, and
  `segments` with `start_ms`, `end_ms` and `text`. They accept up to
  64 MiB and 15 minutes and share one transcription slot. Audio is decoded
  from the first audio track; there is no speaker identification. Temporary
  media is discarded after the request.
