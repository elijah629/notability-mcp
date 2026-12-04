# Workspace and library

One Cargo workspace and one Nix flake live at the root of the `notability-mcp` checkout. The project, service, and package names use `notability-mcp` and the `notability-` prefix.

| Crate | Responsibility |
| --- | --- |
| `notability-mcp` | Stdio and authenticated HTTP MCP, note discovery, retrieval, and authoring |
| `notability-handwriting` | Scrawler English, reference image tracing, DiffMath routing, mixed ink layout, and worksheet generation |
| `notability-diffmath` | Shared math model and checkpoint implementation. The Linux-only Nix trainer builds this crate with its optional training feature |
| `notability-library` | Managed folders and safe relative file resolution |
| `notability-note` | Native `.note` serialization and editable objects, including ink |
| `notability-render` | Native note rendering, PDF output, and extraction |
| `notability-ingest` | WebDAV or local folder ingestion, rotation of processing state, and transcription orchestration |

MCP loads the handwriting library in-process. The handwriting library loads the required style on first use and caches the model and style conditioning for later requests. The Swift helpers in `tools/parakeet/` supply Core ML transcription and optional Vision OCR.

## Managed library

```text
library/
├── notability-mcp.toml
├── cubecl.toml
├── Raw/
├── Processed/
├── Authoring/
│   └── Exports/
├── Assets/
├── Models/
│   ├── scrawler/
│   ├── diffmath/
│   ├── styles/
│   └── parakeet/
├── State/
└── Training/
    ├── diffmath.toml
    ├── cubecl.toml
    ├── vocab.json
    ├── data/
    └── runs/
```

- `Raw/` stores original `.note`, `.pdf`, and Markdown files. Subfolders preserve your collection layout.
- `Processed/` stores PDFs, searchable Markdown, recording transcripts, and processing output for each original.
- `Authoring/Exports/` stores temporary imports and final native notes and PDFs under random IDs. Exports expire automatically. Run `sh tools/migrate-library.sh library` while services are stopped to preserve older generated files in `Authoring/LegacyExports/`.
- `Assets/` contains source images and PDF backgrounds for native note authoring.
- `Models/` contains deployed weights, photo and stroke references, and the transcription models. Downloads may also live under its `.cache/` folder.
- `State/` contains the ingestion database, optional ASR vocabulary, and local service output such as LaunchAgent manifests and logs.
- `Training/` contains Linux-only configs, datasets, runs, optimizer checkpoints, logs, and optional progress previews. Existing historical training files, when present, are archived under `Training/.private/`.

Copy the example TOMLs from `docs/examples/` to their corresponding paths in the library. The shared service config uses `[library] root = "."` because it lives inside the managed directory. The library is Git-ignored. Cargo's build products go to `target/`.

## Platform builds

| Nix app or shell | Platform and use |
| --- | --- |
| `nix run .#notability-mcp` | Apple Silicon Metal or Linux CPU |
| `nix run .#notability-mcp-rocm` | Linux ROCm handwriting inference |
| `nix run .#notability-ingest` | Ingestion on macOS or Linux, with macOS helpers available separately |
| `nix run .#notability-train` | Linux ROCm training, inspection, and export |
| `nix develop .#training` | Linux ROCm toolchain for direct Cargo development |
| `nix develop` | General Rust and document tooling on both platforms |
