"""Query a running local LongScope server and optionally download its MP4 clip."""

import argparse
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen


def search(query, mode="cascade", *, port=8052, output=None):
    origin = f"http://127.0.0.1:{port}"
    payload = json.dumps({"query": query, "mode": mode}).encode()
    request = Request(
        origin + "/v2/video_search", payload, {"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    window = result["windows"][result["rank"]]
    if output is not None:
        if not result["url"].startswith("/v1/clip_stream?"):
            raise ValueError("Unexpected clip endpoint")
        with urlopen(origin + result["url"], timeout=180) as clip:
            if clip.headers.get_content_type() != "video/mp4":
                raise ValueError("Expected an MP4 response")
            with output.open("xb") as dest:
                shutil.copyfileobj(clip, dest)
    return {
        "match": window,
        "forward_calls": result["calls"],
        "timing": result["timing"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--port", type=int, default=8052)
    parser.add_argument(
        "--mode", choices=("coarse", "serial", "batch", "cascade"), default="cascade"
    )
    parser.add_argument(
        "--output", type=Path, help="New MP4 path. Omit for timestamps only."
    )
    print(json.dumps(search(**vars(parser.parse_args())), indent=2, ensure_ascii=False))
