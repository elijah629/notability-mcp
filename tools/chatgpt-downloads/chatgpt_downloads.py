"""MCP Apps file delivery over an already-authenticated private stdio tunnel."""
from pathlib import Path
import os

URI = "ui://widget/notability-export-v5.html"
AUTHOR = {"compose_document", "create_worksheet"}
GENERATED = {"generated", "generated_pdf"}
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
    if method == "resources/read" and params.get("uri") in (URI, OLD_URI, "ui://widget/notability-download.html", "ui://widget/notability-download-v2.html", "ui://widget/notability-export-v3.html", "ui://widget/notability-export-v4.html"):
        ui = {"prefersBorder": True, "csp": {"connectDomains": [], "resourceDomains": []}}
        meta = {
            "ui": ui,
            "openai/widgetDescription": "Native Notability and PDF exports, delivered privately in the same ChatGPT card.",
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
        name = tool.get("name")
        if name in AUTHOR or name == "download_link":
            tool.setdefault("_meta", {}).update({"ui": UI, "openai/outputTemplate": URI})
        if name == "download_link":
            tool["description"] = (
                "Show a private Download button in ChatGPT for an existing note or earlier export. "
                "New worksheets and documents already return a card with both files; do not call this tool again for those."
            )
        elif name in AUTHOR:
            tool["description"] += (
                " In ChatGPT this tool directly returns one download card for the native .note and PDF. "
                "The card follows background jobs automatically. Do not call download_link or print base64 for these files."
            )
        elif name in ("get_file", "get_job"):
            tool.setdefault("_meta", {})["openai/widgetAccessible"] = True
    return result


def card_files(result):
    id_ = result.get("id")
    if not isinstance(id_, str):
        return []
    return [
        {"id": id_, "name": f["name"], "format": f["format"], "bytes": f.get("bytes")}
        for f in result.get("files", [])
        if f.get("format") in GENERATED and isinstance(f.get("name"), str)
    ]


def authoring_reply(reply):
    """Preserve the Rust result and add only the private card payload."""
    result = reply.get("structuredContent")
    if reply.get("isError") or not isinstance(result, dict):
        return reply
    if result.get("status") == "pending" and isinstance(result.get("job_id"), str):
        state = {"job": result["job_id"], "status": "pending"}
        message = "The export card will follow the job and offer both files when ready."
    else:
        files = card_files(result)
        if not files:
            return reply
        state = {"files": files, "status": "completed"}
        message = "Open the attached Notability export card to save the original editable note and PDF."
    reply.setdefault("_meta", {})["notabilityExport"] = state
    result["delivery"] = "chatgpt_widget"
    reply.setdefault("content", []).append({"type": "text", "text": message})
    return reply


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
        "content": [{"type": "text", "text": "The original file is available to the private Notability download card. No public URL was issued."}],
        "structuredContent": {"delivery": "chatgpt_widget", "name": name, "bytes": size},
        "_meta": {"notabilityDownload": {"id": id_, "format": format_, "name": name}},
    }
