# Private ChatGPT file downloads

Use this adapter as the stdio command for an already-authorized **private Secure MCP Tunnel**. It is not an HTTP server or an authentication layer; do not expose it publicly. The child command is the existing Notability stdio server.

```sh
python3 tools/chatgpt-downloads/bridge.py \
  notability-mcp --config /path/to/library/notability-mcp.toml stdio
```

Keep the three files in this directory together. Optionally set `NOTABILITY_WIDGET_DOMAIN` to the app's legitimate HTTPS origin for ChatGPT resource metadata; the card does not contact that origin. Keep credentials out of command arguments and source control. The adapter strips the tunnel API-key environment variables before starting the child.

In ChatGPT plugin settings, **Refresh tools** after installing the adapter or changing the resource URI. A new worksheet or document returns a single in-Chat card containing its editable native note and PDF. The card automatically follows background jobs. Use each file’s download button and confirm ChatGPT’s **Download** prompt. Both buttons are in the one response; some ChatGPT hosts only accept one file per native save confirmation. For an already-existing file, ask the plugin for a downloadable copy. Files are transferred in authenticated chunks on demand, up to 20 MiB per file. The app uses the host's native download capability when available and does not generate a public link. No WebDAV or iPad changes are needed. Refresh the file selection if its temporary export has expired.

The Rust server's stdio and OAuth/HTTPS behaviors are unchanged when this adapter is not used.

On mobile hosts without a native download action, the card can offer the OS Share sheet (if file sharing is available to the embedded frame) or **Save to ChatGPT Library** (if the host exposes the file-upload API). Library storage takes a separate explicit click; native downloads do not create a Library copy. If the mobile host supports neither, open the same conversation in the mobile browser.
