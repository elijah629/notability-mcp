import unittest
import chatgpt_downloads as web

class Delivery(unittest.TestCase):
    def test_background_card_keeps_job_result(self):
        raw = {"structuredContent": {"status": "pending", "job_id": "a"*32, "poll_after_seconds": 3}}
        reply = web.authoring_reply(raw)
        self.assertEqual(reply["_meta"]["notabilityExport"], {"status":"pending", "job":"a"*32})
        self.assertEqual(reply["structuredContent"]["poll_after_seconds"], 3)

    def test_same_response_contains_both_original_files(self):
        files = [
            {"name":"Sample.note","bytes":5030,"format":"generated","url":None},
            {"name":"Sample.pdf","bytes":1581,"format":"generated_pdf","url":None},
        ]
        raw = {"structuredContent": {"id": "b"*32, "files": files}}
        reply = web.authoring_reply(raw)
        meta = reply["_meta"]["notabilityExport"]
        self.assertEqual([item["name"] for item in meta["files"]], ["Sample.note", "Sample.pdf"])
        self.assertTrue(all(item["id"]=="b"*32 for item in meta["files"]))
        self.assertEqual(reply["structuredContent"]["files"], files)

    def test_descriptors_do_not_mount_a_card_for_every_poll(self):
        specs = {"tools":[{"name":name, "description":""} for name in
                 ("create_worksheet","compose_document","get_file","get_job","download_link")]}
        web.describe(specs)
        for t in specs["tools"]:
            if t["name"] in ("get_file","get_job"):
                self.assertNotIn("ui", t["_meta"])
                self.assertTrue(t["_meta"]["openai/widgetAccessible"])
            else:
                self.assertEqual(t["_meta"]["ui"]["resourceUri"], web.URI)

if __name__ == "__main__":
    unittest.main()
