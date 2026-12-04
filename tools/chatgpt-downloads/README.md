# Private ChatGPT file downloads

Use this adapter as the stdio command for an already-authorized **private Secure MCP Tunnel**. It is not an HTTP server or an authentication layer; do not expose it publicly. The child command is the existing Notability stdio server.

```sh
python3 tools/chatgpt-downloads/bridge.py \
  notability-mcp --config /path/to/library/notability-mcp.toml stdio
```

Keep the three files in this directory together. Optionally set `NOTABILITY_WIDGET_DOMAIN` to the app's legitimate HTTPS origin for ChatGPT resource metadata; the card does not contact that origin. Keep credentials out of command arguments and source control. The adapter strips the tunnel API-key environment variables before starting the child.

In ChatGPT plugin settings, **Refresh tools** after installing the adapter or changing the resource URI. In regular Chat, ask the connected plugin for a downloadable copy. The `download_link` tool shows the file's download card instead of a URL. Choose **Prepare download**, **Download file**, then confirm ChatGPT's **Download** prompt. Files are transferred in authenticated chunks on demand, up to 20 MiB per file. The app uses the host's native download capability when available and does not generate a public link. No WebDAV or iPad changes are needed. Refresh the file selection if its temporary export has expired.

The Rust server's stdio and OAuth/HTTPS behaviors are unchanged when this adapter is not used.
