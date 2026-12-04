"""Adapt secure-tunnel discovery and private file downloads for Notability stdio."""
import json
import os
import subprocess
import sys
import chatgpt_downloads as web

LEGACY = "2025-03-26"
MODERN = "2026-07-28"
PRIVATE_CACHE = {"ttlMs": 0, "cacheScope": "private"}


def emit(stream, msg):
    stream.write(json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n")
    stream.flush()


def response(id_, result):
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def error(id_, code, message):
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def main():
    env = os.environ.copy()
    for secret in ("CONTROL_PLANE_API_KEY", "OPENAI_API_KEY"):
        env.pop(secret, None)
    command = sys.argv[1:] or ["notability-mcp", "stdio"]
    child = subprocess.Popen(command, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env)
    initialized = None
    modern = False

    def initialize_child():
        nonlocal initialized
        if initialized is None:
            hello = {"jsonrpc": "2.0", "id": "bridge-initialize", "method": "initialize",
                     "params": {"protocolVersion": LEGACY, "capabilities": {},
                                "clientInfo": {"name": "notability-tunnel-adapter", "version": "1"}}}
            emit(child.stdin, hello)
            initialized = json.loads(child.stdout.readline())["result"]
            emit(child.stdin, {"jsonrpc": "2.0", "method": "notifications/initialized"})

    try:
        for line in sys.stdin:
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError
            except ValueError:
                emit(sys.stdout, error(None, -32600, "Invalid JSON-RPC request"))
                continue
            method = req.get("method")
            id_ = req.get("id")
            if method in ("server/discover", "initialize"):
                if "id" not in req:
                    continue
                initialize_child()
                if method == "server/discover":
                    modern = True
                    meta = {}
                    if "serverInfo" in initialized:
                        meta["io.modelcontextprotocol/serverInfo"] = initialized["serverInfo"]
                    payload = {"resultType": "complete", **PRIVATE_CACHE, "supportedVersions": [MODERN, LEGACY],
                               "capabilities": web.enable_resources(initialized.get("capabilities", {})), "_meta": meta}
                    if "instructions" in initialized:
                        payload["instructions"] = initialized["instructions"]
                    emit(sys.stdout, response(id_, payload))
                else:
                    modern = False
                    emit(sys.stdout, response(id_, {**initialized, "capabilities": web.enable_resources(initialized.get("capabilities", {}))}))
                continue
            if method == "notifications/initialized":
                continue
            if method in ("resources/list", "resources/read", "resources/templates/list") and "id" in req:
                result = web.resource(method, req.get("params") or {})
                if result is None:
                    emit(sys.stdout, error(id_, -32602, "Unknown Notability UI resource"))
                else:
                    emit(sys.stdout, response(id_, {**result, "resultType": "complete", **PRIVATE_CACHE} if modern or initialized is None else result))
                continue
            if initialized is None:
                if method not in ("tools/list", "tools/call", "ping") or "id" not in req:
                    if "id" in req:
                        emit(sys.stdout, error(id_, -32002, "Server must be discovered or initialized first"))
                    continue
                # The private tunnel's control plane can retain discovery across
                # daemon restarts. Reestablish the local legacy session on demand.
                initialize_child()
                modern = True
            params = req.get("params") or {}
            download = method == "tools/call" and params.get("name") == "download_link"
            if download:
                args = params.get("arguments") or {}
                file_id, format_ = args.get("id"), args.get("format")
                if not isinstance(file_id, str) or not isinstance(format_, str):
                    emit(sys.stdout, error(id_, -32602, "Provide a file ID and format"))
                    continue
                req = {**req, "params": {"name":"get_files", "arguments":{"id":file_id}}}
            emit(child.stdin, req)
            if "id" not in req or not method:
                continue
            for raw in child.stdout:
                reply = json.loads(raw)
                if reply.get("id") == id_ and isinstance(reply.get("result"), dict):
                    if method == "tools/list":
                        web.describe(reply["result"])
                        if modern:
                            reply["result"].update(PRIVATE_CACHE)
                    elif download and not reply["result"].get("isError"):
                        reply["result"] = web.delivery(file_id, format_, reply["result"].get("structuredContent") or {})
                    elif method == "tools/call" and params.get("name") in web.AUTHOR:
                        web.authoring_reply(reply["result"])
                if reply.get("id") == id_ and "result" in reply and modern:
                    if isinstance(reply["result"], dict):
                        reply["result"].setdefault("resultType", "complete")
                emit(sys.stdout, reply)
                if reply.get("id") == id_:
                    break
            else:
                emit(sys.stdout, error(id_, -32603, "Local Notability MCP stopped"))
                break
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
