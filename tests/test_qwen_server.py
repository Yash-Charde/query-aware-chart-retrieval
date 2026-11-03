"""The Qwen 'server' backend against a fake OpenAI-compatible server (no GPU, no network)."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml
from PIL import Image

from qacr.data.schema import make_chart
from qacr.io import read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


class FakeServer(BaseHTTPRequestHandler):
    calls = []
    fail_first = True

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeServer.calls.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if FakeServer.fail_first:  # first request: "busy", must be retried
            FakeServer.fail_first = False
            self.send_response(503)
            self.end_headers()
            return
        content = body["messages"][0]["content"]
        assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
        reply = {"choices": [{"message": {"content": f" A bar chart ({body['model']}). "}}]}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_server_backend(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    raw = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    raw["paths"] = {k: str(tmp_path / k) for k in raw["paths"]}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))

    charts = []
    for i in range(5):
        img = tmp_path / f"c{i}.png"
        Image.new("RGB", (3000, 2000) if i == 0 else (64, 48), "white").save(img)  # one oversized image
        charts.append(make_chart(f"src/{i}", "src", "test", img))
    charts.append(make_chart("src/missing", "src", "test", tmp_path / "nope.png"))
    write_jsonl(tmp_path / "processed" / "src" / "charts.jsonl", charts)

    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), MY_KEY="secret123")
    cmd = [sys.executable, "-m", "qacr.preprocess.qwen_describe", "--config", str(cfg_path), "--source", "src",
           "--set", "qwen.backend=server", f"qwen.server_url=http://127.0.0.1:{port}/v1",
           "qwen.server_model=my-vlm", "qwen.api_key_env=MY_KEY", "qwen.concurrency=3"]
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]

    rows = read_jsonl(tmp_path / "cache" / "src" / "qwen_describe.shard0.jsonl")
    ok = {r["chart_id"]: r["text"] for r in rows if "text" in r}
    assert set(ok) == {f"src/{i}" for i in range(5)}
    assert ok["src/0"] == "A bar chart (my-vlm)."
    assert any(r.get("error") and r["chart_id"] == "src/missing" for r in rows)
    assert len(FakeServer.calls) == 6                      # 5 charts + 1 retried request
    assert all(c["path"] == "/v1/chat/completions" for c in FakeServer.calls)
    assert all(c["auth"] == "Bearer secret123" for c in FakeServer.calls)
    assert FakeServer.calls[1]["body"]["temperature"] == 0.0

    # resuming skips finished charts and only retries the failed one
    FakeServer.calls.clear()
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    server.shutdown()
    server.server_close()
    assert res.returncode == 0 and FakeServer.calls == []  # only the missing image, which errors locally
