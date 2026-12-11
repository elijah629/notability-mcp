# Ingestion on macOS

Ingest and MCP read the same `library/notability-mcp.toml`. To use the local folder, put originals under `library/notability/` and start the watcher or run a single scan after the files settle.

```sh
nix run .#notability-ingest -- run --local
nix run .#notability-ingest -- run --once
```

## Transcription and OCR

Set a single `[transcription]` table as shown in [the example TOML](../examples/notability-mcp.toml). The ingestion worker uses its default backend to index embedded recordings. Changing the model does not rewrite existing note backups or force a bulk reprocess. For a new setup on Apple Silicon:

1. Provision Python 3.12, FFmpeg and MLX Audio. Example:
   `uv pip install --python /path/to/venv/bin/python 'mlx-audio @ git+https://github.com/Blaizzy/mlx-audio.git@c69a7fcefa35b98f1fe891edddfc124e02afeb91'`.
2. Download the [Cohere BF16 checkpoint](https://huggingface.co/mlx-community/cohere-transcribe-2.0-bf16)
   and optionally [Qwen3-ASR-1.7B 8-bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit)
   into dedicated local directories. Point `cohere_model` and `qwen_model` to those directories
   and `worker` to `tools/transcription/mlx_worker.py`. Inference is offline.
3. On an old deployment, remove `[mcp.transcription]` and the ingestion-specific audio settings
   before switching both binaries to this shared configuration. Keep the original backups.

For OCR on scanned PDFs, build the optional Vision helper with
`swiftc -O tools/notability-ocr.swift -o library/state/bin/notability-ocr`, then set
`ocr_cli = "state/bin/notability-ocr"` under `[ingest]`. The PDF tool is also configured there.

## WebDAV backups

On macOS, run `nix run .#notability-ingest -- credentials --initialize` to create the password in Keychain. Run `credentials` for the endpoint or `credentials --copy` for the password. Start `nix run .#notability-ingest -- run` for WebDAV and processing. Use the configured loopback port locally or reverse-proxy it over HTTPS for backups from another device.

Use `status` to inspect processing counts and `retry` to retry failed items. If you generate a LaunchAgent plist with the `launch-agent` command, keep the source plist under `library/state/` and use an absolute executable and config path for deployment.
