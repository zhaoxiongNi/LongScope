"""Exercise an actual fragmented MP4 response with generated test frames."""

import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

if not all(
    importlib.util.find_spec(x)
    for x in ("fastapi", "httpx", "av", "numpy", "PIL", "imageio_ffmpeg")
):
    raise unittest.SkipTest("Install the media and http extras")

import av
import numpy as np
from fastapi.testclient import TestClient

from longscope.gallery import Gallery
from longscope.service import create_app
from longscope.video import sample


class MediaTests(unittest.TestCase):
    def test_recall_and_final_window(self):
        dense = np.ones((2, 24, 2048), dtype=np.float32)
        dense[0, :, 0] = -1
        gallery = Gallery({"first": (None, 11.0), "second": (None, 11.0)}, dense)
        query = np.zeros(2048)
        query[0] = 1.0
        windows, prior = gallery.recall(query)
        self.assertEqual(len(windows), 5)
        self.assertTrue(all(w["video_id"] == "second" for w in windows))
        self.assertEqual(prior, sorted(prior, reverse=True))

    def test_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frames.mp4"
            with av.open(str(path), "w") as out:
                stream = out.add_stream("mpeg4", rate=24)
                stream.width, stream.height = 64, 48
                for i in range(48):
                    rgb = np.full((48, 64, 3), i * 4, np.uint8)
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    out.mux(stream.encode(frame))
                out.mux(stream.encode())
            self.assertEqual(sample(path, 1.0, 2.0).shape, (16, 168, 280, 3))
            gallery = SimpleNamespace(videos={"test": (path, 2.0)})
            with TestClient(create_app(SimpleNamespace(gallery=gallery))) as client:
                url = "/v1/clip_stream?video_id=test&start=1&end="
                self.assertEqual(client.get(url + "2.01").status_code, 422)
                self.assertEqual(
                    client.get(url.replace("test", "other") + "2").status_code, 404
                )
                response = client.get(url + "2")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["content-type"], "video/mp4")
                with av.open(io.BytesIO(response.content)) as video:
                    self.assertGreater(sum(1 for _ in video.decode(video=0)), 0)
                invalid = client.post(
                    "/v2/video_search", json={"query": "x", "mode": "unknown"}
                )
                self.assertEqual(invalid.status_code, 422)
