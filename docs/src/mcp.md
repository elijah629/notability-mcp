# MCP retrieval and authoring

The synchronized backup library is read-only to MCP. Use `search` for ranked full-text results with snippets and available file formats, `fetch` for document text and transcripts, and `list_notes` to browse. An incremental SQLite index is rebuilt at startup and refreshed every 30 seconds. It is derived data and may be deleted while the service is stopped.

Use `compose_document` to request a native Notability file and a PDF in one operation. Supply a typed document containing all text, ink, shapes and handwriting objects. For an existing library PDF, set `source_pdf` to its note ID and provide page entries corresponding to the original PDF pages. This makes a flattened PDF-background copy, not a lossless edit of the native note. Native append remains restricted to compatible legacy archives. General native preview rendering requires macOS Quartz.

Generated artifacts are isolated in `authoring/exports`, published atomically, and expire after 24 hours by default. Enable browser downloads behind the authenticated HTTPS service to get temporary links in the composition response. Keep the downloaded file locally. Repeated downloads are permitted until expiry; the raw source and processed files are never altered by authoring.

Use `generate_ink` for standalone strokes or `create_worksheet` for automatic mixed English/LaTeX layout. Configure Scrawler and DiffMath in the shared TOML; prepare Scrawler weights with `python3 crates/notability-handwriting/prepare_weights.py`. The default model locations are `ml/models/scrawler` and `ml/models/diffmath/math.safetensors`.

Omit `seed` for fresh handwriting. For `generate_ink` and `create_worksheet`, an optional seed is a reproducible base for the whole request, and the result reports the base used. Each generated equation or text segment, including repeated content, gets a distinct variation. In `compose_document`, each handwriting object can supply its own base; object and segment order determine the variation. Reuse the same input, styles and seed to reproduce the ink.

For uploaded PDFs, configure exact trusted download hostnames under `mcp.upload_hosts`. The `inspect_document` and `compose_document` tools advertise ChatGPT file parameters. Inspect returns a temporary ID, page geometry and a raster preview; compose with that ID or pass an attached PDF directly. PDF inputs are size-limited, HTTPS-only, and fetched without redirects or proxy use. All original pages must be represented in the composition. Temporary imports are removed after successful composition or expiry. Use `get_files` for fresh download links. Use `background: true` for long compositions. The response provides an explicit job ID; `get_job` returns pending, completed, failed or interrupted. Job results persist until expiry, but active work is interrupted on process restart. Direct `.note` attachment import and lossless modern archive editing are not implemented in this change.

## Profiling handwriting latency

Run the MCP server with `NOTABILITY_PROFILE=1` to emit local, content-free `phase=... wall_ms=...` lines to stderr. It records model initialization, handwriting, layout, native/PDF export and their subphases. GPU submission timing and readback timing are not separate GPU kernel counters: the readback may wait for queued diffusion and decoder work. Use the combined GPU span for comparisons. Compare a fresh process and a second request on the same process with the same text, seed, precision and sampler settings. Do not log raw MCP payloads when profiling private notes. For a separate diagnostic run, `NOTABILITY_PROFILE_GPU_DETAIL=1` reports synchronized DiT operation totals. The synchronization itself adds overhead, so leave it off for latency benchmarks and normal service.

Long worksheets can set `background: true` and poll `get_job`, just like composition. Four or more display equations use a background job by default; `background: false` requests the original synchronous result. A background job changes response timing, not render quality.

DiffMath reuses the prompt's alignment, attention masks and cross-attention key/value projections across diffusion steps. It does not change the weights, seed, precision, guidance or step count. Set `NOTABILITY_DISABLE_MATH_CACHE=1` for the uncached comparison path.

### Consistent math size

Handwritten math uses one math-em scale in worksheets, mixed English/math ink and explicitly positioned handwritten equations. Math layout estimates the nominal expression extent, then scales all of its original pen strokes uniformly. A line containing a fraction or a superscript is allowed to be taller; it is not squeezed into the same bounding-box height as a lone variable. Small glyph differences are inherent in the model. For long math that cannot fit at the shared worksheet size, split it into shorter display equations rather than relying on automatic shrinking. Use an explicit object size when different sizing is intentional.
