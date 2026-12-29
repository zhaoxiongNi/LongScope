"""Local HTTP entry points and one serialized GPU search lane."""

import asyncio
import json
import logging
from time import perf_counter
from typing import Literal
from urllib.parse import urlencode

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .clip_response import ClipResponse
from .gallery import Encoder, Gallery
from .ranking import decide, tiou
from .video import clip_command, sample


class Request(BaseModel):
    query: str = Field(min_length=2, max_length=2048, pattern=r"\S")
    mode: Literal["coarse", "serial", "batch", "cascade"] = "cascade"


class Engine:
    def __init__(self, gallery, encoder, reranker, policy):
        self.gallery = gallery
        self.encoder = encoder
        self.reranker = reranker
        self.policy = policy

    def search(self, query, mode):
        import torch

        started = perf_counter()
        vector = self.encoder.query(query)
        encoded = perf_counter()
        windows, prior = self.gallery.recall(vector, query)
        recalled = perf_counter()
        times = {
            "encode": encoded - started,
            "recall": recalled - encoded,
            "decode": 0.0,
            "forward_gpu": 0.0,
        }
        calls = 0

        def score():
            nonlocal calls
            clips = []
            for w in windows:
                t = perf_counter()
                path, _ = self.gallery.videos[w["video_id"]]
                frames = sample(path, w["start"], w["end"])
                times["decode"] += perf_counter() - t
                clips.append((frames, w["end"] - w["start"]))
            result = []
            with torch.inference_mode():
                for batch in [[c] for c in clips] if mode == "serial" else [clips]:
                    before = torch.cuda.Event(enable_timing=True)
                    after = torch.cuda.Event(enable_timing=True)
                    before.record()
                    delta = self.reranker.score(query, batch)
                    after.record()
                    after.synchronize()
                    times["forward_gpu"] += before.elapsed_time(after) / 1000
                    result.extend(delta.tolist())
                    calls += 1
            return result

        result = decide(prior, score, mode=mode, **self.policy)
        url = "/v1/clip_stream?" + urlencode(windows[result["rank"]])
        times["score_wall"] = perf_counter() - recalled
        return dict(**result, windows=windows, calls=calls, url=url, timing=times)


def create_app(engine):
    app = FastAPI(title="LongScope")
    gate = asyncio.Semaphore(1)
    slots = asyncio.Semaphore(4)

    @app.post("/v2/video_search")
    async def search(request: Request):
        if "<|" in request.query:
            raise HTTPException(422, "Reserved model tokens are not allowed")
        queued = perf_counter()
        async with gate:
            wait = perf_counter() - queued
            try:
                result = await run_in_threadpool(
                    engine.search, request.query, request.mode
                )
            except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
                logging.getLogger(__name__).exception("Search failed")
                raise HTTPException(
                    503, "Unable to score the requested video windows"
                ) from exc
            result["timing"]["queue"] = wait
            return result

    @app.get("/v1/clip_stream")
    async def clip(video_id: str, start: float, end: float):
        if video_id not in engine.gallery.videos:
            raise HTTPException(404, "Unknown video")
        media, duration = engine.gallery.videos[video_id]
        if end - start > duration * (2 / 3) + 1e-6:
            raise HTTPException(422, "Interval exceeds the largest indexed window")
        try:
            command = clip_command(media, start, end, duration)
        except ValueError as exc:
            raise HTTPException(422, "Invalid clip interval") from exc
        return ClipResponse(command, slots)

    return app


def load_engine(args, policy):
    from .reranker import Reranker

    gallery = Gallery.load(args)
    encoder = Encoder(args.embedding)
    del encoder.net.visual
    reranker = Reranker(args.reranker, adapter=args.adapter)
    return Engine(gallery, encoder, reranker, policy)


def score_dev(args):
    engine = load_engine(args, {"alpha": 0.0, "threshold": 0.0})
    rows = []
    for item in json.loads(args.queries.read_bytes()):
        if item["split"] != "dev":
            raise ValueError("Only development data is accepted for calibration")
        key, a, b = item["truth"]
        if not 0 <= a < b <= engine.gallery.videos[key][1]:
            raise ValueError("Invalid reference interval")
        result = engine.search(item["query"], "serial")
        labels = [
            w["video_id"] == key and tiou((a, b), (w["start"], w["end"])) >= 0.5
            for w in result["windows"]
        ]
        rows.append(
            {
                "source": item["source"],
                "prior": result["prior"],
                "delta": result["delta"],
                "hit": labels,
            }
        )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, allow_nan=False)


def serve(args):
    import uvicorn

    policy = json.loads(args.policy.read_bytes())["policy"]
    uvicorn.run(create_app(load_engine(args, policy)), host="127.0.0.1", port=args.port)
