"""Real ipywidgets / Pillow, simulated llama.cpp HTTP responses."""
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import ipywidgets as W

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "Cell5c.py").read_text()


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.res = self.api.post.return_value
        self.res.status_code = 200
        self.res.json.return_value = {"choices": [{"message": {"content": "回答"}}]}
        self.ns = dict(BASE="http://127.0.0.1:8080", PORT=8080, AUTH={"Authorization": "Bearer offline"},
                       MODEL_ALIAS="demo", ENABLE_VISION=True, MMPROJ_PATH="vision", requests=self.api)
        with patch("IPython.display.display"):
            exec(SOURCE, self.ns)
        self.ui = self.ns["kaggle_chat"]

    def ask(self, text):
        self.ui.prompt.value = text
        self.ui.send.click()

    def upload(self, data):
        rec = dict(name="test.png", type="image/png", size=len(data),
                   last_modified=datetime.now(timezone.utc), content=memoryview(data))
        if W.__version__.startswith("7"):
            self.ui.attach({"new": {"test.png": rec}})
        else:
            self.ui.upload.value = (rec,)

    def test_embedded(self):
        nb = json.loads((ROOT / "2_run_server.ipynb").read_bytes())
        self.assertEqual("".join(nb["cells"][16]["source"]), SOURCE)
        self.assertIsInstance(self.ui.panel, W.VBox)

    def test_multiturn_and_thinking(self):
        self.ask("first")
        self.assertFalse(self.api.post.call_args.kwargs["json"]["chat_template_kwargs"]["enable_thinking"])
        self.ui.think.value = True
        self.ask("second")
        req = self.api.post.call_args.kwargs
        self.assertTrue(req["json"]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual([m["content"] for m in req["json"]["messages"]], ["first", "回答", "second"])
        self.assertEqual(req["headers"], self.ns["AUTH"])
        self.assertFalse(req["allow_redirects"])
        for n in range(8):
            self.ask(str(n))
        self.assertEqual(len(self.ui.history), 12)
        self.assertEqual(len(self.ui.cards), 6)

    def test_photo_followup_and_clear(self):
        buf = BytesIO()
        Image.new("RGB", (1600, 900), "navy").save(buf, "PNG")
        self.upload(buf.getvalue())
        self.assertTrue(self.ui.photo)
        self.ask("")
        self.assertIsNone(self.ui.photo)
        self.ask("颜色？")
        first = self.api.post.call_args.kwargs["json"]["messages"][0]["content"]
        self.assertTrue(first[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.upload(buf.getvalue())
        self.ui.clear.click()
        self.assertEqual(self.ui.history, [])
        self.assertEqual(self.ui.cards, [])
        self.assertFalse(self.ui.photo)
        self.assertNotIn("base64", self.ui.feed.value)
        self.assertFalse(self.ui.upload.value)

    def test_failed_send_retains_draft(self):
        self.ask("first")
        self.res.status_code = 503
        self.ask("retry")
        self.assertEqual(self.ui.prompt.value, "retry")
        self.assertEqual(len(self.ui.history), 2)
        self.assertFalse(self.ui.send.disabled)
        self.assertIn("503", self.ui.status.value)

    def test_plain_text_safety(self):
        self.res.json.return_value = {"choices": [{"message": {"content": "<think>private</think><script>"}}]}
        self.ask("<img>")
        self.assertNotIn("private", self.ui.feed.value)
        self.assertIn("&lt;script&gt;", self.ui.feed.value)
        self.assertIn("&lt;img&gt;", self.ui.feed.value)

    def test_bad_image_and_vision_disabled(self):
        self.upload(b"not a photo")
        self.assertIsNone(self.ui.photo)
        self.assertIn("无法读取", self.ui.status.value)
        self.ns["MMPROJ_PATH"] = None
        self.assertTrue(self.ns["NotebookChat"]().upload.disabled)
