"""MCP Apps file delivery over an already-authenticated private stdio tunnel."""
from pathlib import Path
import os

URI = "ui://widget/notability-download-v2.html"
OLD_URI = "ui://notability/download.html"
MIME = "text/html;profile=mcp-app"
LIMIT = 20 * 1024 * 1024
UI = {"resourceUri": URI, "visibility": ["model", "app"]}
RESOURCE = {"uri": URI, "name": "Notability downloads", "mimeType": MIME}


def enable_resources(capabilities):
    return {**capabilities, "resources": {}}


def resource(method, params):
    if method == "resources/list":
        return {"resources": [RESOURCE]}
    if method == "resources/templates/list":
        return {"resourceTemplates": []}
    if method == "resources/read" and params.get("uri") in (URI, OLD_URI, "ui://widget/notability-download.html"):
        ui = {"prefersBorder": True, "csp": {"connectDomains": [], "resourceDomains": []}}
        meta = {
            "ui": ui,
            "openai/widgetDescription": "Private Notability downloads. Click Prepare download, then Download file.",
            "openai/widgetPrefersBorder": True,
            "openai/widgetCSP": {"connect_domains": [], "resource_domains": []},
            "openai/ui": {"availableDisplayModes": ["inline"]},
        }
        domain = os.environ.get("NOTABILITY_WIDGET_DOMAIN")
        if domain:
            ui["domain"] = domain
            meta["openai/widgetDomain"] = domain
        return {"contents": [{
            "uri": params["uri"], "mimeType": MIME,
            "text": Path(__file__).with_name("download.html").read_text("utf-8"),
            "_meta": meta,
        }]}
    return None


def describe(result):
    for tool in result.get("tools", []):
        meta = tool.setdefault("_meta", {}) if tool.get("name") in ("download_link", "get_file") else None
        if tool.get("name") == "download_link":
            meta.update({"ui": UI, "openai/outputTemplate": URI})
            tool["description"] = (
                "Show a private Download button in ChatGPT for the exact existing note or export. "
                "Invoke this tool when the user requests a downloadable file. It returns an in-Chat "
                "button instead of a public URL. Do not substitute base64 or write a new copy."
            )
        elif tool.get("name") == "get_file":
            meta["openai/widgetAccessible"] = True
    return result


def delivery(id_, format_, result):
    """Adapt real get_files metadata; bytes are fetched only on the user's click."""
    file = next((f for f in result.get("files", []) if f.get("format") == format_), None)
    if not file:
        return {"isError": True, "content": [{"type": "text", "text": "That file format is not available."}]}
    size = file.get("bytes")
    # Existing-note metadata may omit bytes; the UI checks the first authenticated chunk.
    if isinstance(size, int) and size > LIMIT:
        return {"isError": True, "content": [{"type": "text", "text": "This file exceeds the 20 MiB in-Chat download limit."}]}
    name = file.get("name") or {
        "note": "Notability.note", "generated": "Notability.note",
        "pdf": "Notability.pdf", "generated_pdf": "Notability.pdf",
        "markdown": "Notability.md", "source_markdown": "Notability.md",
    }.get(format_, "Notability")
    return {
        "content": [{"type": "text", "text": "The file is ready in the private Notability download card. No public URL was issued."}],
        "structuredContent": {"delivery": "chatgpt_widget", "name": name, "bytes": size},
        "_meta": {"notabilityDownload": {"id": id_, "format": format_, "name": name}},
    }
