import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

import bridge


def raw_payload(data, offset=0, total=None):
    return dict(offset=offset, total_bytes=len(data) if total is None else total,
                base64=base64.b64encode(data).decode())


class RawFiles(unittest.TestCase):
    def test_read_in_chunks_without_modifying_bytes(self):
        data = bytes(range(256)) * 100
        offset = 0
        output = bytearray()
        while offset is not None:
            part = bridge.original_chunk(raw_payload(data[offset:], offset, len(data)), 1001)
            blob = base64.b64decode(part["base64"], validate=True)
            self.assertEqual(hashlib.sha256(blob).hexdigest(), part["sha256"])
            self.assertEqual(len(blob), part["chunk_bytes"])
            output.extend(blob)
            offset = part["next_offset"]
        self.assertEqual(output, data)

    def test_completed_job_inlines_both_small_files_and_removes_urls(self):
        files = [dict(format=name, bytes=len(data), url="old", download_url="old2")
                 for name, data in [("generated", b"note"), ("generated_pdf", b"pdf")]]
        doc = dict(status="completed", result=dict(id="sample", files=files))
        originals = {"generated": b"note", "generated_pdf": b"pdf"}
        bridge.authoring_reply(doc, lambda _, fmt: raw_payload(originals[fmt]))
        for file in files:
            self.assertNotIn("url", file)
            self.assertNotIn("download_url", file)
            self.assertEqual(base64.b64decode(file["base64"]), originals[file["format"]])

    def test_keeps_pending_job_and_large_file_descriptors(self):
        pending = dict(status="pending", job_id="abcd", poll_after_seconds=3)
        document = dict(id="sample", files=[dict(format="generated", bytes=99999)])
        for value in (pending, document):
            bridge.authoring_reply(value, lambda *_: self.fail("Should not read pending or large"))
        self.assertNotIn("base64", document["files"][0])
        self.assertEqual(pending["status"], "pending")

    def test_pending_progress_is_visible_to_text_only_clients(self):
        value = {"status": "pending", "elapsed_ms": 10300, "progress": {
            "phase": "handwriting", "completed_units": 4, "total_units": 13,
            "estimated_render_seconds_remaining": 33}}
        message = bridge.result_text(value)
        self.assertIn("4/13 handwriting units", message)
        self.assertIn("10.3s elapsed", message)
        self.assertIn("excludes export", message)
        self.assertIn("same job ID", message)

    def test_tools_advertise_bytes_not_download_ui(self):
        tools = [{"name": name, "inputSchema": {"properties": {}}}
                 for name in ["get_file", "create_worksheet", "download_link"]]
        result = {"tools": tools}
        bridge.describe(result)
        self.assertEqual([t["name"] for t in result["tools"]], ["get_file", "create_worksheet"])
        self.assertIn("max_bytes", result["tools"][0]["inputSchema"]["properties"])
        self.assertTrue(all("_meta" not in tool for tool in result["tools"]))


class StatusWidget(unittest.TestCase):
    def test_only_explicit_watch_mounts_a_widget(self):
        authors = ["get_job", "get_file", "create_worksheet", "move_strokes"]
        result = {"tools": [{"name": name, "inputSchema": {"properties": {}}}
                            for name in authors]}
        bridge.describe(result)
        tools = {tool["name"]: tool for tool in result["tools"]}
        self.assertEqual(set(tools) - set(authors), {"watch_job", "get_job_status"})
        self.assertTrue(all("_meta" not in tools[name] for name in authors))
        self.assertEqual(tools["watch_job"]["_meta"]["ui"]["resourceUri"], bridge.STATUS_URI)
        self.assertNotIn("resourceUri", tools["get_job_status"]["_meta"]["ui"])
        self.assertTrue(tools["get_job_status"]["_meta"]["openai/widgetAccessible"])
        self.assertIn("downloadable chat attachments", tools["move_strokes"]["description"])

    def test_widget_resource_has_no_download_code_or_external_origins(self):
        resource = bridge.status_resource("resources/read", {"uri": bridge.STATUS_URI})
        contents = resource["contents"][0]
        self.assertEqual(contents["_meta"]["ui"]["csp"], {"connectDomains": [], "resourceDomains": []})
        for forbidden in ["get_file", "ui/download-file", "uploadFile", "<script src=", "https://"]:
            self.assertNotIn(forbidden, contents["text"])
        self.assertIsNone(bridge.status_resource("resources/read", {"uri": "ui://widget/notability-download.html"}))

    def test_status_bridge_never_fetches_or_forwards_file_bytes(self):
        worker = textwrap.dedent("""
            import json,sys
            for line in sys.stdin:
                req = json.loads(line)
                if "id" not in req:
                    continue
                if req["method"] == "initialize":
                    result = {"capabilities":{"tools":{}}}
                else:
                    assert req["params"]["name"] == "get_job", req["params"]
                    assert set(req["params"]["arguments"]) == {"id"}
                    result = {"structuredContent":{"job_id":req["params"]["arguments"]["id"],
                        "status":"completed","status_summary":"Done",
                        "result":{"id":"export","files":[{"base64":"forbidden","url":"forbidden"}]},
                        "other":"forbidden"},"content":[{"type":"text","text":"forbidden"}],
                        "_meta":{"private":"forbidden"}}
                print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":result}),flush=True)
        """)
        incoming = [
            {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "watch_job", "arguments": {"id": "a"*32}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "get_job_status", "arguments": {"id": "b"*32}}},
        ]
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("bridge.py")), sys.executable, "-u", "-c", worker],
            input="".join(json.dumps(message)+"\n" for message in incoming),
            text=True, capture_output=True, timeout=5, check=True,
        )
        self.assertNotIn("forbidden", result.stdout)
        discovery, watch, poll = [json.loads(line)["result"] for line in result.stdout.splitlines()]
        self.assertIn("resources", discovery["capabilities"])
        self.assertEqual(watch["_meta"]["notabilityJobStatus"]["result"], {"id": "export"})
        self.assertEqual(poll["structuredContent"]["result"], {"id": "export"})
        self.assertNotIn("_meta", poll)


if __name__ == "__main__":
    unittest.main()
