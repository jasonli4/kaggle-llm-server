"""Offline regression tests; never contact Kaggle, Cloudflare or a GPU."""
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
cells = json.loads((ROOT / "2_run_server.ipynb").read_bytes())["cells"]


def code(i):
    return "".join(cells[i]["source"])


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.ns = dict(TUNNEL_MODE="off", PORT=8080, Path=Path, os=os,
                       time=time, subprocess=subprocess)
        exec(code(10), self.ns)

    def test_syntax(self):
        for c in cells:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), "server", "exec")
        compile((ROOT / "chat.py").read_bytes(), "chat.py", "exec")

    def test_cuda_ready(self):
        with patch.dict(os.environ), patch("subprocess.run", return_value=Mock(returncode=0)), \
                patch("subprocess.Popen") as pip:
            exec(code(6), dict(WORKING="/kaggle/working"))
            pip.assert_not_called()

    def test_off(self):
        with patch("subprocess.Popen") as start:
            exec(code(16), self.ns)
            start.assert_not_called()

    def test_quick(self):
        exec(code(16), self.ns)
        self.ns.update(TUNNEL_MODE="quick", verify_server=Mock(), server_proc=Mock())
        for log, status, message in [
            ("quick tunnel provisioning failed with status 429: [10000] Tunnelstore request failed", 1, "429"),
            ("failed", 1, "退出码 1"),
            ("https://api.trycloudflare.com/tunnel", None, "60 秒"),
            ("https://demo.trycloudflare.com\nRegistered tunnel connection", None, None),
        ]:
            child = Mock()
            child.poll.return_value = status

            def launch(args, stdout, **kwargs):
                stdout.write(log.encode())
                stdout.flush()
                return child

            self.ns["tunnel_proc"] = None
            with patch("shutil.which", return_value="fake"), patch("subprocess.Popen", launch), \
                    patch("time.sleep") as sleep:
                try:
                    if message:
                        with self.assertRaisesRegex((RuntimeError, TimeoutError), message):
                            self.ns["connect"]()
                        self.assertIsNone(self.ns["tunnel_url"])
                        if status:
                            sleep.assert_not_called()
                        else:
                            child.terminate.assert_called_once()
                    else:
                        self.ns["connect"]()
                        self.assertEqual(self.ns["tunnel_url"], "https://demo.trycloudflare.com")
                    self.ns["server_proc"].terminate.assert_not_called()
                finally:
                    Path(self.ns["tunnel_log"]).unlink()

    def test_auth_and_generation(self):
        for anonymous in (200, 302, 429, 500, 401, 403):
            api = Mock()
            self.ns.update(requests=api, MODEL_ALIAS="demo", server_proc=Mock())
            self.ns["server_proc"].poll.return_value = None
            health, models = Mock(status_code=200), Mock(status_code=200)
            health.json.return_value = {"status": "ok"}
            models.json.return_value = {"data": [{"id": "demo"}]}
            api.get.side_effect = [health, models, models]
            ok = Mock(status_code=200)
            ok.json.return_value = {"choices": [{"message": {"content": "你好"}}]}
            api.post.side_effect = [Mock(status_code=anonymous), ok, ok]
            if anonymous not in (401, 403):
                with self.assertRaisesRegex(RuntimeError, f"匿名推理检查 HTTP {anonymous}"):
                    exec(code(14), self.ns)
                self.assertEqual(api.post.call_count, 1)
            else:
                exec(code(14), self.ns)
                self.assertEqual(self.ns["answer"], "你好")
                first, second, _ = api.post.call_args_list
                self.assertTrue(first.args[0].endswith("/v1/chat/completions"))
                self.assertNotIn("headers", first.kwargs)
                self.assertFalse(first.kwargs["allow_redirects"])
                self.assertEqual(second.kwargs["json"], first.kwargs["json"])
                self.assertEqual(second.kwargs["headers"], self.ns["AUTH"])
                api.get.side_effect = [health, models]
                api.post.side_effect = [Mock(status_code=anonymous), Mock(status_code=401)]
                with self.assertRaisesRegex(RuntimeError, "带密钥推理检查失败"):
                    self.ns["verify_server"]()

    def test_named(self):
        exec(code(16), self.ns)
        self.ns.update(TUNNEL_MODE="named", PUBLIC_HOST="llm.example.org", verify_server=Mock())
        secrets = Mock()
        secrets.UserSecretsClient.return_value.get_secret.return_value = "test-only"

        def launch(args, stdout, env, **kwargs):
            self.assertEqual(args, ["fake", "tunnel", "run"])
            self.assertEqual(env["TUNNEL_TOKEN"], "test-only")
            stdout.write(b"Registered tunnel connection")
            stdout.flush()
            child = Mock()
            child.poll.return_value = None
            return child

        with patch.dict(sys.modules, kaggle_secrets=secrets), patch("shutil.which", return_value="fake"), \
                patch("subprocess.Popen", launch):
            try:
                self.ns["connect"]()
                self.assertEqual(self.ns["tunnel_url"], "https://llm.example.org")
            finally:
                Path(self.ns["tunnel_log"]).unlink()

    def test_client(self):
        sdk = Mock()
        client = sdk.OpenAI.return_value
        client.models.list.return_value.data = []
        create = client.chat.completions.create
        create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content="你好"))]
        with patch.dict(sys.modules, openai=sdk), patch.dict(os.environ, LLM_API_KEY="offline"), \
                patch.object(sys, "argv", ["chat.py", "--url", "https://demo.trycloudflare.com/v1"]), \
                patch("builtins.input", side_effect=["hi", "/exit"]), contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(ROOT / "chat.py"), run_name="__main__")
        self.assertFalse(create.call_args.kwargs["stream"])
        self.assertEqual(sdk.OpenAI.call_args.kwargs["base_url"], "https://demo.trycloudflare.com/v1")
