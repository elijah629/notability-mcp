"""Private Secure MCP Tunnel version adapter and raw file delivery."""
import base64
import binascii
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

LEGACY = "2025-03-26"
MODERN = "2026-07-28"
PRIVATE_CACHE = {"ttlMs": 0, "cacheScope": "private"}
CHUNK_BYTES = 8 * 1024
MAX_CHUNK_BYTES = 64 * 1024
INLINE_BYTES = 12 * 1024
AUTHORS = {"append_ink", "compose_document", "create_worksheet", "copy_native_note", "write_on_note", "move_strokes"}
STATUS_URI = "ui://widget/notability-progress-v1.html"
STATUS_MIME = "text/html;profile=mcp-app"
STATUS_RESOURCE = {"uri": STATUS_URI, "name": "Notability live job progress", "mimeType": STATUS_MIME}
STATUS_TOOLS = {"watch_job", "get_job_status"}
STATUS_ID = re.compile(r"[0-9a-fA-F]{32}")
STATUS_INSTRUCTIONS = (
    "When the user asks for a live progress bar, call watch_job with the existing job ID "
    "after starting authoring in the background. The optional status-only card polls "
    "get_job_status. Keep get_job/get_file for the original output files; never send "
    "the status card in place of those attachments."
)
FILE_INSTRUCTIONS = (
    "To deliver files in ChatGPT, use the client's file-creation or code tool to "
    "base64-decode the original bytes into separate files with the supplied names "
    "and extensions. Use files[].base64 when present. Otherwise call get_file, "
    "starting at offset 0 and following next_offset until null. Decode each "
    "chunk separately, validate its sha256, concatenate in byte-offset order "
    "and verify the final byte count. In ChatGPT, save to /mnt/data when a Python "
    "file tool is available and return normal sandbox download links for the "
    ".note and PDF, not base64, export IDs, a widget or a browser URL. Do not "
    "recreate the note or claim an attachment is ready before the files exist. "
    "If the client cannot create a file, state that limitation."
)


def emit(stream, msg):
    stream.write(json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n")
    stream.flush()


def response(id_, result):
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def error(id_, code, message):
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def status_resource(method, params):
    if method == "resources/list":
        return {"resources": [STATUS_RESOURCE]}
    if method == "resources/templates/list":
        return {"resourceTemplates": []}
    if params.get("uri") != STATUS_URI:
        return None
    ui = {"prefersBorder": True, "csp": {"connectDomains": [], "resourceDomains": []}}
    meta = {
        "ui": ui,
        "openai/widgetDescription": "Live progress for an existing Notability job. This card only shows status.",
        "openai/widgetPrefersBorder": True,
        "openai/widgetCSP": {"connect_domains": [], "resource_domains": []},
        "openai/ui": {"availableDisplayModes": ["inline"]},
    }
    # Preserve the existing optional sandbox origin configuration, without added permissions.
    domain = os.environ.get("NOTABILITY_WIDGET_DOMAIN")
    if domain:
        ui["domain"] = domain
        meta["openai/widgetDomain"] = domain
    return {"contents": [{
        "uri": STATUS_URI,
        "mimeType": STATUS_MIME,
        "text": Path(__file__).with_name("progress.html").read_text(encoding="utf-8"),
        "_meta": meta,
    }]}


def status_descriptor(name):
    watch = name == "watch_job"
    ui = {"visibility": ["model"] if watch else ["model", "app"]}
    meta = {"ui": ui}
    if watch:
        ui["resourceUri"] = STATUS_URI
        meta["openai/outputTemplate"] = STATUS_URI
    else:
        meta["openai/widgetAccessible"] = True
    return {
        "name": name,
        "title": "Watch Notability job" if watch else "Read Notability job status",
        "description": (
            "Show a live status-only progress bar for an existing Notability job when requested. "
            "No files are returned. Once done, use get_job/get_file for the original files."
            if watch else
            "Poll measured progress of an existing Notability job without retrieving files. "
            "Use this for status only, or get_job/get_file when you need the output files."
        ),
        "inputSchema": {
            "type": "object", "additionalProperties": False, "required": ["id"],
            "properties": {"id": {"type": "string", "pattern": "^[0-9a-fA-F]{32}$"}},
        },
        "annotations": {
            "readOnlyHint": True, "destructiveHint": False,
            "idempotentHint": True, "openWorldHint": False,
        },
        "_meta": meta,
    }


def job_status_only(payload):
    """Keep an allowlist; never give the status widget file data, private URLs or raw errors."""
    view = {key: payload[key] for key in (
        "job_id", "status", "elapsed_ms", "poll_after_seconds", "status_summary",
    ) if key in payload}
    progress = payload.get("progress")
    if isinstance(progress, dict):
        view["progress"] = {key: progress[key] for key in (
            "phase", "completed_units", "total_units", "estimated_render_seconds_remaining",
            "render_units_per_second", "completed_phase_ms", "display",
        ) if key in progress}
    result = payload.get("result")
    if (payload.get("status") == "completed" and isinstance(result, dict)
            and isinstance(result.get("id"), str)):
        view["result"] = {"id": result["id"]}
    return view


def describe(result):
    tools = result.get("tools", [])
    result["tools"] = [tool for tool in tools if tool.get("name") != "download_link"]
    names = {tool.get("name") for tool in result["tools"]}
    if "get_job" in names:
        result["tools"].extend(status_descriptor(name) for name in
                               ("watch_job", "get_job_status") if name not in names)
    for tool in result["tools"]:
        name = tool.get("name")
        if name not in AUTHORS | {"get_job", "get_file", "get_files"}:
            continue
        if name == "get_file":
            tool["description"] = (
                "Read original file bytes as base64 with byte offsets, total size and a chunk SHA-256. "
                "Use the client's file tool to produce a real downloadable attachment. "
                "Request another chunk at next_offset until it is null. Do not paste base64 in chat."
            )
            tool["inputSchema"]["properties"]["max_bytes"] = {
                "type": "integer", "minimum": 1, "maximum": MAX_CHUNK_BYTES, "default": CHUNK_BYTES,
                "description": "Maximum decoded bytes in this chunk. Lower it if the chat tool output is truncated.",
            }
        elif name == "get_job":
            tool["description"] = (
                "Poll the same Notability job at its indicated interval. Report its measured stage, elapsed time, and completed/total handwriting units. If provided, remaining render time is a rough estimate. Never start a replacement just because it is pending. On completion returns file "
                "descriptors and inline bytes for small files. Save the original note and PDF as native "
                "chat attachments via the file-creation tool; call get_file for any remaining bytes."
            )
        elif name == "get_files":
            tool["description"] = "List original file names, formats and byte sizes. Use get_file for their bytes."
        else:
            tool["description"] = tool.get("description", "") + (
                " Return the actual files as downloadable chat attachments, not a custom card. "
                "Use the inline bytes or get_file, then decode into client files. "
                "For a pending job, wait for get_job and attach both outputs when complete."
            )


def original_chunk(payload, limit):
    raw = base64.b64decode(payload["base64"], validate=True)
    offset, total = payload["offset"], payload["total_bytes"]
    if offset + len(raw) > total or (not raw and offset < total):
        raise ValueError("Invalid original file payload")
    raw = raw[:limit]
    end = offset + len(raw)
    return {**payload, "base64": base64.b64encode(raw).decode("ascii"),
            "chunk_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
            "next_offset": end if end < total else None}


def metadata_only(result):
    for file in result.get("files", []):
        for key in ("url", "download_url", "expires_in"):
            file.pop(key, None)


def authoring_reply(result, read):
    if result.get("status") == "pending":
        return
    if result.get("status") == "completed":
        result = result.get("result", {})
    id_ = result.get("id")
    if not isinstance(id_, str):
        return
    metadata_only(result)
    budget = INLINE_BYTES
    for entry in result.get("files", []):
        size, format_ = entry.get("bytes"), entry.get("format")
        if not isinstance(size, int) or not 0 <= size <= budget or not isinstance(format_, str):
            continue
        try:
            blob = original_chunk(read(id_, format_), MAX_CHUNK_BYTES)
        except (KeyError, TypeError, ValueError, binascii.Error):
            continue  # Preserve the export even if inline delivery fails.
        if blob["total_bytes"] != size or blob["next_offset"] is not None or blob["offset"] != 0:
            continue
        entry.update(base64=blob["base64"], sha256=blob["sha256"])
        budget -= size


def result_text(payload):
    if payload.get("status") == "pending":
        prog = payload.get("progress")
        if isinstance(prog, dict):
            phase = {
                "preparing": "Preparing source pages",
                "preparing_ink": "Preparing selected ink paths",
                "handwriting": "Generating handwriting",
                "writing_note": "Writing the native Notability file",
                "exporting_pdf": "Exporting the PDF",
            }.get(prog.get("phase"), "Working")
            total, done = prog.get("total_units"), prog.get("completed_units")
            count = f"; {done}/{total} handwriting units" if isinstance(total, int) and total else ""
            elapsed = payload.get("elapsed_ms")
            timing = f"; {elapsed / 1000:.1f}s elapsed" if isinstance(elapsed, int) else ""
            estimate = prog.get("estimated_render_seconds_remaining")
            remaining = f"; roughly {estimate}s of handwriting left (excludes export)" if isinstance(estimate, int) else ""
            return f"{phase}{count}{timing}{remaining}. Poll the same job ID after the indicated delay; files are not ready yet."
        return "Notability is still working. Poll the same job ID after the indicated delay."
    if payload.get("status") in {"failed", "interrupted"}:
        return f"Notability job {payload['status']}. See the structured result for details."
    return "Original file transfer data is in the structured result."


def main():
    env = os.environ.copy()
    for secret in ("CONTROL_PLANE_API_KEY", "OPENAI_API_KEY"):
        env.pop(secret, None)
    command = sys.argv[1:] or ["notability-mcp", "stdio"]
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True, encoding="utf-8", env=env)
    initialized = None
    modern = False
    private_id = 0

    def child_call(req):
        emit(child.stdin, req)
        for raw in child.stdout:
            reply = json.loads(raw)
            if reply.get("id") == req["id"]:
                return reply
            emit(sys.stdout, reply)
        raise EOFError

    def initialize_child():
        nonlocal initialized
        if initialized is None:
            hello = {"jsonrpc": "2.0", "id": "bridge-initialize", "method": "initialize",
                     "params": {"protocolVersion": LEGACY, "capabilities": {},
                                "clientInfo": {"name": "notability-tunnel-adapter", "version": "2"}}}
            initialized = child_call(hello)["result"]
            instructions = initialized.get("instructions", "")
            initialized["instructions"] = f"{instructions} {STATUS_INSTRUCTIONS} {FILE_INSTRUCTIONS}".strip()
            initialized.setdefault("capabilities", {}).setdefault("resources", {})
            emit(child.stdin, {"jsonrpc": "2.0", "method": "notifications/initialized"})

    def read_bytes(file_id, format_):
        nonlocal private_id
        private_id += 1
        req = {"jsonrpc": "2.0", "id": f"notability-file-{private_id}", "method": "tools/call",
               "params": {"name": "get_file", "arguments": {"id": file_id, "format": format_, "offset": 0}}}
        return child_call(req)["result"]["structuredContent"]

    try:
        for line in sys.stdin:
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError
            except ValueError:
                emit(sys.stdout, error(None, -32600, "Invalid JSON-RPC request"))
                continue
            method, id_ = req.get("method"), req.get("id")
            if method in ("server/discover", "initialize"):
                if "id" not in req:
                    continue
                initialize_child()
                modern = method == "server/discover"
                if modern:
                    meta = {}
                    if "serverInfo" in initialized:
                        meta["io.modelcontextprotocol/serverInfo"] = initialized["serverInfo"]
                    payload = {"resultType": "complete", **PRIVATE_CACHE, "supportedVersions": [MODERN, LEGACY],
                               "capabilities": initialized.get("capabilities", {}), "_meta": meta,
                               "instructions": initialized["instructions"]}
                else:
                    payload = initialized
                emit(sys.stdout, response(id_, payload))
                continue
            if method == "notifications/initialized":
                continue
            if method in ("resources/list", "resources/templates/list", "resources/read") and "id" in req:
                try:
                    resource = status_resource(method, req.get("params") or {})
                except OSError:
                    emit(sys.stdout, error(id_, -32603, "Notability status card is unavailable"))
                    continue
                if resource is None:
                    emit(sys.stdout, error(id_, -32602, "Unknown Notability UI resource"))
                else:
                    if modern or initialized is None:
                        resource.update(resultType="complete", **PRIVATE_CACHE)
                    emit(sys.stdout, response(id_, resource))
                continue
            if initialized is None:
                if method not in ("tools/list", "tools/call", "ping") or "id" not in req:
                    if "id" in req:
                        emit(sys.stdout, error(id_, -32002, "Server must be discovered or initialized first"))
                    continue
                initialize_child()  # The control plane may retain discovery between restarts.
                modern = True
            if "id" not in req:
                emit(child.stdin, req)
                continue
            params = req.get("params") or {}
            name = params.get("name")
            is_status = method == "tools/call" and name in STATUS_TOOLS
            if is_status:
                args = params.get("arguments") or {}
                job_id = args.get("id") if isinstance(args, dict) else None
                if not isinstance(job_id, str) or not STATUS_ID.fullmatch(job_id):
                    emit(sys.stdout, error(id_, -32602, "Provide a valid Notability job ID"))
                    continue
                req = {**req, "params": {**params, "name": "get_job", "arguments": {"id": job_id}}}
            is_file = method == "tools/call" and name in {"download_link", "get_file"}
            if is_file:
                args = dict(params.get("arguments") or {})
                limit = args.pop("max_bytes", CHUNK_BYTES)
                if type(limit) is not int or not 1 <= limit <= MAX_CHUNK_BYTES:
                    emit(sys.stdout, error(id_, -32602, "max_bytes must be an integer from 1 to 65536"))
                    continue
                req = {**req, "params": {**params, "name": "get_file", "arguments": args}}
            started = time.monotonic_ns()
            reply = child_call(req)
            elapsed_ms = (time.monotonic_ns() - started) // 1_000_000
            result = reply.get("result")
            if isinstance(result, dict):
                if method == "tools/list":
                    describe(result)
                    if modern:
                        result.update(PRIVATE_CACHE)
                elif is_status and (result.get("isError") or
                                    not isinstance(result.get("structuredContent"), dict)):
                    result = {"isError": True, "content": [{
                        "type": "text", "text": "Could not read the status of this Notability job.",
                    }]}
                    reply["result"] = result
                elif method == "tools/call" and not result.get("isError"):
                    payload = result.get("structuredContent")
                    if isinstance(payload, dict):
                        if name in AUTHORS | {"generate_ink"}:
                            payload.setdefault("elapsed_ms", elapsed_ms)
                        if is_file:
                            payload = original_chunk(payload, limit)
                        elif is_status:
                            payload = job_status_only(payload)
                            result = {"structuredContent": payload, "content": [{
                                "type": "text",
                                "text": payload.get("status_summary") or (
                                    "Export finished. Use get_job/get_file for the original files."
                                    if payload.get("status") == "completed" else result_text(payload)
                                ),
                            }]}
                            if name == "watch_job":
                                result["_meta"] = {"notabilityJobStatus": payload}
                            reply["result"] = result
                        elif name in AUTHORS | {"get_job"}:
                            authoring_reply(payload, read_bytes)
                        elif name == "get_files":
                            metadata_only(payload)
                        if is_file or name in AUTHORS | {"get_job", "get_files"}:
                            result["structuredContent"] = payload
                            result["content"] = [{"type": "text", "text": result_text(payload)}]
                if modern:
                    result.setdefault("resultType", "complete")
            emit(sys.stdout, reply)
    finally:
        child.stdin.close()
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyError, ValueError, BrokenPipeError):
        print("Notability tunnel adapter lost the local MCP connection", file=sys.stderr)
        sys.exit(1)
