# MCP retrieval and authoring

The synchronized backup library is read-only to MCP. Use `search` for ranked full-text results with snippets and available file formats, `fetch` for document text and transcripts, and `list_notes` to browse. An incremental SQLite index is rebuilt at startup and refreshed every 30 seconds. It is derived data and may be deleted while the service is stopped.

Use `compose_document` to request a native Notability file and a PDF in one operation. Supply a typed document containing all text, ink, shapes and handwriting objects. For an existing library PDF, set `source_pdf` to its note ID and provide page entries corresponding to the original PDF pages. This makes a flattened PDF-background copy, not a lossless edit of the native note. Native append remains restricted to compatible legacy archives. General native preview rendering requires macOS Quartz.

Generated artifacts are isolated in `Authoring/Exports`, published atomically, and expire after 24 hours by default. Enable browser downloads behind the authenticated HTTPS service to get temporary links in the composition response. Keep the downloaded file locally. Repeated downloads are permitted until expiry; the raw source and processed files are never altered by authoring.

Use `generate_ink` for standalone strokes or `create_worksheet` for automatic mixed English/LaTeX layout. Configure Scrawler and DiffMath in the shared TOML; prepare Scrawler weights with `python3 crates/notability-handwriting/prepare_weights.py`. The default model locations are `Models/scrawler` and `Models/diffmath/math.safetensors`.

Direct attachment ingestion, asynchronous jobs and lossless modern archive editing are not implemented in this change.
