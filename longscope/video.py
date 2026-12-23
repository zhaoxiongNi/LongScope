"""Local catalog, timestamp-based frame selection and bounded clip delivery."""

import hashlib
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageOps


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def catalog(path):
    root = path.resolve().parent
    videos = {}
    for row in json.loads(path.read_bytes()):
        key = row["id"]
        media = (root / row["path"]).resolve(strict=True)
        duration = row["duration"]
        if not isinstance(key, str) or not key or key in videos:
            raise ValueError("Expected unique, nonempty video IDs")
        if not media.is_relative_to(root) or not media.is_file():
            raise ValueError("Video must be a file inside the catalog directory")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid duration")
        if digest(media) != row["sha256"]:
            raise ValueError(f"Video digest mismatch for {key}")
        videos[key] = (media, duration)
    if not videos:
        raise ValueError("Empty catalog")
    return videos


def bounds(start, end, duration):
    if not (math.isfinite(duration) and 0 <= start < end <= duration):
        raise ValueError("Clip outside the video")


def sample(path: Path, start, end, count=16, size=(280, 168)):
    """Decode in presentation order. Keep at most one frame per temporal bin."""
    if not (0 <= start < end and count > 0):
        raise ValueError("Invalid sample interval")
    frames = {}
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 2
        origin = stream.start_time or 0
        if start:
            src.seek(origin + int(start / stream.time_base), stream=stream)
        for frame in src.decode(stream):
            if frame.pts is None:
                continue
            t = float((frame.pts - origin) * stream.time_base)
            if t >= end:
                break
            if t < start:
                continue
            u = (t - start) * count / (end - start)
            index = min(int(u), count - 1)
            distance = abs(u - index - 0.5)
            if index not in frames or distance < frames[index][0]:
                frames[index] = distance, frame
    if not frames:
        raise ValueError("No video frame in requested interval")
    if count == 48 and len(frames) != 48:
        raise ValueError("Indexing requires 48 occupied temporal bins")
    return np.stack(
        [
            np.asarray(
                ImageOps.pad(frame.to_image(), size, method=Image.Resampling.BICUBIC)
            )
            for _, frame in sorted(frames.values(), key=lambda item: item[1].pts)
        ]
    )


def clip_command(media, start, end, duration):
    import imageio_ffmpeg

    bounds(start, end, duration)
    return [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.9f}",
        "-i",
        str(media),
        "-t",
        f"{end - start:.9f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+frag_keyframe+empty_moov+default_base_moof",
        "-f",
        "mp4",
        "pipe:1",
    ]
