"""The example client talks to a real loopback HTTP server with fixture responses."""

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from examples.search import search


class ClientTests(unittest.TestCase):
    def test_selected_window_and_download(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, body, mime):
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, data))
                response = {
                    "windows": [{"start": 1}, {"start": 5}],
                    "rank": 1,
                    "calls": 1,
                    "timing": {},
                    "url": "/v1/clip_stream?start=5",
                }
                self.reply(json.dumps(response).encode(), "application/json")

            def do_GET(self):
                requests.append(self.path)
                self.reply(b"fixture", "video/mp4")

        with (
            HTTPServer(("127.0.0.1", 0), Handler) as server,
            tempfile.TemporaryDirectory() as tmp,
        ):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                output = Path(tmp) / "test.mp4"
                result = search("boat", port=server.server_port, output=output)
                self.assertEqual(result["match"]["start"], 5)
                self.assertEqual(output.read_bytes(), b"fixture")
                self.assertEqual(
                    requests,
                    [
                        ("/v2/video_search", {"query": "boat", "mode": "cascade"}),
                        "/v1/clip_stream?start=5",
                    ],
                )
                with self.assertRaises(FileExistsError):
                    search("boat", port=server.server_port, output=output)
            finally:
                server.shutdown()
                thread.join()
