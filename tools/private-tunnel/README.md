# Private tunnel file transport

Run the compatibility adapter as the stdio command for an already authorized private Secure MCP Tunnel:

```sh
python3 tools/private-tunnel/bridge.py \
  notability-mcp --config /path/to/library/notability-mcp.toml stdio
```

The adapter serves no web pages or UI resources, strips tunnel API keys from the child environment, and returns file data over MCP. It doesn't alter the server's direct stdio or HTTP behavior or any iPad/WebDAV configuration.

Refresh tools in ChatGPT after changing from the old widget. Generate the note and PDF once. Completed authoring calls include both file descriptors. Small files may include complete base64 bytes inline; for other files clients call `get_file` until `next_offset` is null. Use the client-side file tool to decode each chunk, verify its SHA-256, concatenate in byte-offset order, verify the total size, and return native file attachments. In ChatGPT with Python file creation, write to `/mnt/data` and return the corresponding `sandbox:` links. Attachment creation requires a client with a file tool; sending bytes alone cannot enable that capability on a host.
