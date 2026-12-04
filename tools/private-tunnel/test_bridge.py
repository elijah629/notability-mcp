import base64
import hashlib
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


if __name__ == "__main__":
    unittest.main()
