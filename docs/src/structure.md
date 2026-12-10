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
| `notability-transcription` | Shared local decoding, windowing and MLX inference for uploads and note recordings |
| `notability-ingest` | WebDAV or local folder ingestion, rotation of processing state, and transcription orchestration |

MCP loads the handwriting library in-process. The handwriting library loads the required style on first use and caches the model and style conditioning for later requests. The local MLX worker supplies transcription; the optional Swift helper supplies Vision OCR.

## Managed library

```text
library/
├── notability-mcp.toml
├── cubecl.toml
├── notability/                # Original WebDAV backups (read-only to MCP)
├── processed/                 # Derived PDFs and searchable transcripts
├── authoring/
│   ├── exports/               # Temporary imports, jobs and exports
│   └── legacy-exports/        # Optional preserved historical files
├── assets/                    # Authoring inputs
├── state/                     # Databases, service helpers and logs
└── ml/
    ├── scrawler/
    │   ├── *.pt               # Original source checkpoints
    │   ├── *.safetensors      # Converted inference weights
    │   ├── vocab.json
    │   ├── manifest.json
    │   └── styles/            # Personal handwriting references
    ├── transcription/         # Optional local MLX runtime and checkpoints
    └── diffmath/
        ├── math.safetensors   # Deployable native inference bundle
        ├── diffmath.toml
        ├── cubecl.toml
        ├── vocab.json
        ├── data/              # Original dataset archives
        ├── prepared/          # Fingerprinted native databases
        │   └── unions/
        └── runs/              # Checkpoints, optimizers, logs
```

Managed directory names are lowercase. Original note names and collection subfolders are unchanged. WebDAV stores backups directly in `notability/`. MCP authoring never writes into that tree or `processed/`.

Only the service config and required inference files need copying to the Mac. Scrawler source checkpoints and DiffMath training archives, corpora and optimizer state are not needed for inference. The trainer resolves paths relative to its TOML; the service resolves weights relative to `ml/` and reference images relative to `ml/scrawler/styles/`. The optional `[export].path` is relative to the training config. The library is Git-ignored.

Stop ingestion, MCP and training before migration:

```sh
sh tools/migrate-library.sh library --remove-diffink
```

The script does not delete original data; it refuses conflicting destinations and preserves old generated documents. Default training corpora and checkpoint paths are migrated without changing fingerprints. Review custom absolute paths in your TOMLs and regenerate service manifests containing old paths.

## Platform builds

| Nix app or shell | Platform and use |
| --- | --- |
| `nix run .#notability-mcp` | Apple Silicon Metal or Linux CPU |
| `nix run .#notability-mcp-rocm` | Linux ROCm handwriting inference |
| `nix run .#notability-ingest` | Ingestion on macOS or Linux, with macOS helpers available separately |
| `nix run .#notability-train` | Linux ROCm training, inspection, and export |
| `nix develop .#training` | Linux ROCm toolchain for direct Cargo development |
| `nix develop` | General Rust and document tooling on both platforms |
