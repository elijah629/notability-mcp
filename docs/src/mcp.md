# MCP retrieval and authoring

The synchronized backup library is read-only to MCP. Use `search` for ranked full-text results with snippets and available file formats, `fetch` for document text and transcripts, and `list_notes` to browse. An incremental SQLite index is rebuilt at startup and refreshed every 30 seconds. It is derived data and may be deleted while the service is stopped.

Use `compose_document` to request a native Notability file and a PDF in one operation. Supply a typed document containing all text, ink, shapes and handwriting objects. For an existing library PDF, set `source_pdf` to its note ID and provide page entries corresponding to the original PDF pages. This makes a flattened PDF-background copy, not a lossless edit of the native note. Native append remains restricted to compatible legacy archives. General native preview rendering requires macOS Quartz.

Generated artifacts are isolated in `authoring/exports`, published atomically, and expire after 24 hours by default. The private tunnel adapter can deliver original bytes without a browser URL or custom widget. Save those bytes using the client’s native file tool. See `tools/private-tunnel/README.md`. Enable browser downloads behind the authenticated HTTPS service to get temporary links in the composition response. Keep the downloaded file locally. Repeated downloads are permitted until expiry; the raw source and processed files are never altered by authoring.

Use `generate_ink` for standalone strokes or `create_worksheet` for automatic mixed English/LaTeX layout. Configure Scrawler and DiffMath in the shared TOML; prepare Scrawler weights with `python3 crates/notability-handwriting/prepare_weights.py`. The default model locations are `ml/models/scrawler` and `ml/models/diffmath/math.safetensors`.

Omit `seed` for fresh handwriting. For `generate_ink` and `create_worksheet`, an optional seed is a reproducible base for the whole request, and the result reports the base used. Each generated equation or text segment, including repeated content, gets a distinct variation. In `compose_document`, each handwriting object can supply its own base; object and segment order determine the variation. Reuse the same input, styles and seed to reproduce the ink.

For uploaded PDFs, configure exact trusted download hostnames under `mcp.upload_hosts`. The `inspect_document` and `compose_document` tools advertise ChatGPT file parameters. Inspect returns a temporary ID, page geometry and a raster preview; compose with that ID or pass an attached PDF directly. Attachment downloads are size-limited and HTTPS-only. Every redirect is checked against the host policy and DNS-pinned to public IPv4; proxies are not used. Regional ChatGPT attachment hosts under OpenAI’s domain are supported; shared hosting services still need exact administrator-approved names. All original pages must be represented in the composition. Temporary imports are removed after successful composition or expiry. Use `get_files` for fresh download links. Use `background: true` for long compositions. The response provides an explicit job ID; `get_job` returns pending, completed, failed or interrupted. Job results persist until expiry, but active work is interrupted on process restart. Direct `.note` attachment import and lossless modern archive editing are not implemented in this change.

Scrawler caches the style-only FiLM projections across text lines, without changing the sampler or model. Set `NOTABILITY_DISABLE_ENGLISH_FILM_CACHE=1` to compare against the uncached path.

Set `mcp.warm_models = true` on an always-on generation server to exercise the default English and math models once in the background at startup. Search, note reads and status checks remain available. `model_status` reports startup readiness and per-model time; handwriting requests during warmup should wait and retry. Neither the warmup samples nor their strokes are saved. The engines remain resident until the MCP process stops; new tensor shapes can still incur some first-use compilation. Model-free deployments can leave this off.

## Standalone audio transcription

Enable the shared `[transcription]` table and attach audio or video to `transcribe_audio`. The first audio track streams through bounded model windows with no recording-duration cap. Attachment transport still accepts up to 64 MiB; ChatGPT can impose a smaller client limit. Poll `get_transcription` after `poll_after_seconds`, then follow `result.next_offset` for every timestamped segment. The normal export retention policy applies. Temporary audio is deleted after processing.

Cohere Transcribe 2.0 BF16 is the default; set `backend: "qwen"` for Qwen3-ASR-1.7B. `language: "auto"` lets either recognize audio without a specified language. A code like `"es"` specifies the spoken language. Qwen reports detected languages and window-level timings. Cohere supplies word timing where alignment is available, but does not identify its auto-detected language in the result. `diarize: true` labels dominant left/right channels only where speakers were separately recorded.

Use `transcribe_note_recording` with a synced native note ID and a one-based `recording` number
(default: 1). It accepts the same model and language options and returns a fresh job without changing
either the note or its existing indexed transcript. New or changed backups automatically use this
same engine when processed by ingestion.

The direct authenticated `POST /transcribe` endpoint returns the transcript in its HTTP response and accepts the same options as query parameters. It is separate from the ChatGPT tool and remains synchronous.

## Native worksheets and ink

Search by the original worksheet title and use `inspect_document` for a page image or `inspect_ink` for exact native page dimensions and region-filtered pen paths. The coordinate origin is the top left of the page. Ink results include stable path indices for that page, cubic controls and styling; page through `next_offset` and narrow the region when results are large. Read-only ink inspection supports legacy and modern notes that the renderer can decode.

Use `copy_native_note` to create a separate export without flattening the source. For compatible legacy GLKeyedArchiver notes, `write_on_note` makes a separate native copy and adds page-local pen strokes, `handwritten_latex`, or `handwriting` while keeping the original embedded PDF and existing objects. Use `copy_strokes` with selected indices from `inspect_ink` to carry over unfilled solid pen geometry into a new region; original pressure and opacity variations are not replayed. Modern archives are not writable through this route. Use PDF-background composition if the report says a native source is not writable.

For positioned worksheet math, group one signed coefficient or short answer into each `handwritten_latex` object and specify a nonoverlapping `cell: [x,y,width,height]`. The MCP fits the existing generated ink uniformly into the padded cell. Plain integer cells also drop extremely small disconnected artifacts without treating signs, decimals or dotted variables as noise. Review measured collisions with `inspect_layout`; use `inspect_ink` to locate `native_curve_index` and `move_strokes` to translate selected curves on a new native copy without rerendering them.

A long job can use the optional status-only `watch_job` card in a supported client or poll `get_job_status`. The card never fetches or presents file bytes. Retrieve files separately through the normal export path.

## Profiling handwriting latency

Run the MCP server with `NOTABILITY_PROFILE=1` to emit local, content-free `phase=... wall_ms=...` lines to stderr. It records model initialization, handwriting, layout, native/PDF export and their subphases. GPU submission timing and readback timing are not separate GPU kernel counters: the readback may wait for queued diffusion and decoder work. Use the combined GPU span for comparisons. Compare a fresh process and a second request on the same process with the same text, seed, precision and sampler settings. Do not log raw MCP payloads when profiling private notes. For a separate diagnostic run, `NOTABILITY_PROFILE_GPU_DETAIL=1` reports synchronized DiT operation totals. The synchronization itself adds overhead, so leave it off for latency benchmarks and normal service.

Long worksheets can set `background: true` and poll `get_job`, just like composition. Four or more worksheet segments or positioned handwriting objects use a background job by default; `background: false` requests the original synchronous result. A background job changes response timing, not render quality. `get_job` reports its stage, completed and total handwriting units, elapsed milliseconds and completed phase timings. After several units it may provide a rough estimate for the remaining handwriting only, not the PDF export. The initial cold unit is excluded from that estimate.

DiffMath reuses the prompt's alignment, attention masks and cross-attention key/value projections across diffusion steps. It does not change the weights, seed, precision, guidance or step count. Set `NOTABILITY_DISABLE_MATH_CACHE=1` for the uncached comparison path.

### Consistent math size

Both handwriting engines share a glyph scale. By default, all authoring tools use an 18-point nominal size and the same 0.92-point pen, independent of glyph size. Inline math and prose share a baseline. A lowercase variable is not stretched to a full line height, and fractions and superscripts retain their own proportions. Set the same explicit `size` and `width` on all objects if you need different defaults. For native cell placement, set `fit.preserve_scale: true` to reject cells that are too small instead of shrinking that row or symbol. `inspect_layout` reports the requested size, pen width, and applied fit scale. Split an oversized display into shorter lines rather than shrinking unrelated ink.
