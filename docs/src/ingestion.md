# Ingestion on macOS

Ingest and MCP read the same `library/notability-mcp.toml`. To use the local folder, put originals under `library/notability/` and start the watcher or run a single scan after the files settle.

```sh
nix run .#notability-ingest -- run --local
nix run .#notability-ingest -- run --once
```

## Transcription and OCR

Build the Swift helper with Xcode's command line tools on macOS 15 or newer. Ingest looks for it at `library/state/bin/notability-parakeet` by default.

```sh
swift build -c release --package-path tools/parakeet --scratch-path "$PWD/target/parakeet"
install -d -m 700 library/state/bin
install -m 755 target/parakeet/release/notability-parakeet library/state/bin/
library/state/bin/notability-parakeet --prepare
```

Preparation downloads Parakeet and its vocabulary rescoring models into `library/ml/models/parakeet/`. Ingestion runs Core ML transcription with those models, then indexes the recording text alongside the note. Put global vocabulary terms in `library/state/vocabulary.txt`, one per line. Optional topic-specific terms go in `library/state/vocabulary-contexts.json`, where each key is a case-insensitive substring of the note context and each value is an array of terms.

For OCR on scanned PDFs, build the Vision helper with `swiftc -O tools/parakeet/notability-ocr.swift -o library/state/bin/notability-ocr`, then set `ocr_cli = "state/bin/notability-ocr"`. Configure `ffmpeg` and `pdftotext` in `[ingest]`.

## WebDAV backups

On macOS, run `nix run .#notability-ingest -- credentials --initialize` to create the password in Keychain. Run `credentials` for the endpoint or `credentials --copy` for the password. Start `nix run .#notability-ingest -- run` for WebDAV and processing. Use the configured loopback port locally or reverse-proxy it over HTTPS for backups from another device.

Use `status` to inspect processing counts and `retry` to retry failed items. If you generate a LaunchAgent plist with the `launch-agent` command, keep the source plist under `library/state/` and use an absolute executable and config path for deployment.
