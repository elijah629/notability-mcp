# MCP and handwriting

Run commands from the workspace root. To run from a different working directory, pass the absolute path to `library/notability-mcp.toml` with `--config`.

## Connect a client

For a local stdio client, configure the command below with your absolute checkout path.

```sh
nix run /path/to/handwriting-models#notability-mcp -- \
  --config /path/to/handwriting-models/library/notability-mcp.toml stdio
```

For a remote client such as ChatGPT, configure the `[mcp]` and `[mcp.oauth]` sections, place the loopback listener behind HTTPS, and run `nix run .#notability-mcp -- http`. Give the client the public `/mcp` URL. Configure your OAuth server with HTTPS discovery, token introspection and the public MCP URL as the access token audience. Allow the configured subjects and grant `notes:read` for discovery and retrieval or both `notes:read` and `notes:write` for authoring. Supply the introspection credential through the environment variable named in `secret_env`.

Use `search` or `list_notes` to discover notes. Call `fetch` for searchable Markdown and recording transcripts, `get_note_files` to discover the source and processed formats, and `get_file` for content chunks. With browser downloads enabled, `download_link` issues an expiring browser URL.

## Configure handwriting

The `english` style uses Scrawler. Copy a cropped photo of one handwritten line to `library/Models/styles/sample.jpg` or set the path to your own reference. PNG, JPEG, and WebP work. Each style supports multiple references and optional sample transcriptions. For existing online ink, set `strokes = true` on the reference and supply one JSON line object in an array, with `text` and `strokes`. Each stroke is an ordered list of `[x, y]` points.

Use the existing prepared Scrawler model files or convert the pinned English-capable weights from the workspace root:

```sh
python3 crates/notability-handwriting/prepare_weights.py
```

The conversion requires Python with `torch`, `safetensors`, and `huggingface_hub`. It writes to `library/Models/scrawler/`. See the [weight license](https://huggingface.co/levossadtchi/Scrawler-open) and the notices shipped beside the handwriting crate. The runtime runs in Rust.

The `math` style uses the DiffMath bundle at `library/Models/diffmath/math.safetensors`. Change the checkpoint or add other named styles in the shared service TOML. Restart MCP after replacing models or references. The built-in budgets are 16 denoising steps and one candidate for English and 32 steps for math. Set `steps` or English `attempts` per style when you need more compute per request.

## Generate editable ink

Call `generate_ink` for strokes or `create_worksheet` for a paginated native note and PDF. Send prose and LaTeX in one text field. Use `$...$` for inline math, `$$...$$` for display math, and blank lines for writing space.

Example arguments to `create_worksheet`:

```json
{
  "title": "Algebra review",
  "content": {
    "text": "Solve $2x+3=11$ and show your work.\n\nThen simplify $$\\frac{x+1}{2}.$$",
    "style": "english",
    "math_style": "math",
    "seed": 0
  }
}
```

Open the returned `generated` file in Notability to edit the strokes. Use the returned PDF for printing. Call `create_note` for an explicit page layout with text, images, shapes, and handwriting objects. Call `append_ink` to add strokes to a compatible note while preserving its original.
