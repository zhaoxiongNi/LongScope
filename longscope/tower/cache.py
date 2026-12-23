"""Optional reuse of frozen Qwen3-VL video features, preserving original LM inputs."""

import hashlib
import json
import math
from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import nn

POLICY = "frozen-ordered-video-v1"


@dataclass(frozen=True)
class VideoPlan:
    keys: tuple
    grid: tuple
    counts: tuple


def cpu_video_plan(batch):
    pixels, geometry = batch["pixel_values_videos"], batch["video_grid_thw"]
    if (
        pixels.device.type != "cpu"
        or geometry.device.type != "cpu"
        or "pixel_values" in batch
    ):
        raise ValueError(
            "Reuse expects the exact CPU processor's ordered video-only tensors"
        )
    grid = tuple(tuple(row) for row in geometry.tolist())
    if not grid or any(len(row) != 3 or min(row) < 1 for row in grid):
        raise ValueError("Expected non-empty positive T/H/W triples")
    counts = tuple(math.prod(row) for row in grid)
    if sum(counts) != pixels.shape[0]:
        raise ValueError("Video geometry differs from processed patch count")
    keys = []
    for row, clip in zip(grid, pixels.split(counts), strict=True):
        if not torch.isfinite(clip).all():
            raise ValueError("Nonfinite video patches cannot be cached")
        raw = clip.detach().contiguous().view(torch.uint8).numpy()
        signature = json.dumps(
            [row, str(clip.dtype), list(clip.shape)], separators=(",", ":")
        ).encode()
        digest = hashlib.sha256(signature + b"\n")
        digest.update(raw)
        keys.append(digest.hexdigest())
    return VideoPlan(tuple(keys), grid, counts)


class FrozenVideoFeatures:
    """Per-rank, process-local LRU. Never persists derived visual features."""

    def __init__(self, model, weight_identity, cache_mib):
        self.visual = model.visual
        self.original = model.get_video_features
        self.weight_identity = weight_identity
        self.limit = cache_mib * 1024 * 1024
        self.bytes = 0
        self.cache = OrderedDict()
        self.plan = None
        self.stats = None
        self.versions = None
        self.scope = None
        model.get_video_features = self.get_video_features

    def contract(self, device, dtype):
        visual = self.visual
        if (
            any(p.requires_grad for p in visual.parameters())
            or any(m.training for m in visual.modules())
            or any(
                isinstance(m, nn.modules.batchnorm._BatchNorm) for m in visual.modules()
            )
        ):
            raise RuntimeError(
                "Feature reuse requires an entirely frozen eval-mode visual tower"
            )
        versions = tuple(
            (id(p), p._version) for p in (*visual.parameters(), *visual.buffers())
        )
        current = (str(device), str(dtype), visual.config._attn_implementation)
        if self.versions is None:
            self.versions, self.scope = versions, current
        if versions != self.versions or current != self.scope:
            raise RuntimeError(
                "Local visual weights, buffers, device, dtype or attention backend changed"
            )

    def lookup(self, key):
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)
        return self.cache[key][0]

    def save(self, key, feature):
        size = sum(x.numel() * x.element_size() for x in feature)
        if size > self.limit or not self.limit:
            return
        while self.bytes + size > self.limit:
            _, (_, evicted) = self.cache.popitem(last=False)
            self.bytes -= evicted
        self.cache[key] = (
            tuple(x.detach().to("cpu", copy=True) for x in feature),
            size,
        )
        self.bytes += size

    def get_video_features(self, pixels, grid):
        if self.plan is None:
            raise RuntimeError(
                "Reuse requires identity bound to this exact processor call"
            )
        return self.forward(pixels, grid, self.plan)

    def forward(self, pixels, grid, plan):
        self.contract(pixels.device, self.visual.dtype)
        if pixels.requires_grad or grid.requires_grad:
            raise ValueError(
                "No pixel or geometry gradient may be cut by frozen feature reuse"
            )
        if tuple(map(tuple, grid.tolist())) != plan.grid or len(pixels) != sum(
            plan.counts
        ):
            raise ValueError(
                "CPU video plan differs from inputs delivered to visual tower"
            )
        merge = self.visual.spatial_merge_size
        if any(h % merge or w % merge for _, h, w in plan.grid):
            raise ValueError("Video grid cannot be partitioned at merge boundaries")
        keys = tuple((self.scope, key) for key in plan.keys)
        unique = dict.fromkeys(keys)
        first_index = {key: idx for idx, key in reversed(tuple(enumerate(keys)))}
        cached = {key: hit for key in unique if (hit := self.lookup(key)) is not None}
        misses = [key for key in unique if key not in cached]
        features = {
            key: tuple(x.to(pixels.device) for x in media)
            for key, media in cached.items()
        }
        clips = pixels.split(plan.counts)
        # A persistent hit must match its cold path regardless of the other
        # clips in the next batch or whether the preceding run was resumed.
        groups = (
            [(key,) for key in misses] if self.limit else [misses] if misses else []
        )
        for group in groups:
            expected = [first_index[key] for key in group]
            subset = (
                torch.cat([clips[idx] for idx in expected])
                if len(expected) != len(keys)
                else pixels
            )
            subset_grid = grid[expected] if len(expected) != len(keys) else grid
            # All visual weights are frozen. no_grad produces ordinary tensors
            # which the language model may safely save in its backward path.
            with torch.no_grad():
                primary, deep = self.original(subset, subset_grid)
            sizes = [plan.counts[idx] // merge**2 for idx in expected]
            if (
                [len(x) for x in primary] != sizes
                or len(deep) != len(self.visual.deepstack_visual_indexes)
                or any(len(x) != sum(sizes) for x in deep)
            ):
                raise RuntimeError("Official visual merge or DeepStack layout changed")
            levels = [tensor.split(sizes) for tensor in deep]
            for key, parts in zip(
                group, zip(primary, *levels, strict=True), strict=True
            ):
                features[key] = parts
                self.save(key, parts)
        restored = [features[key] for key in keys]
        self.stats = {
            "requested_clips": len(keys),
            "distinct_clips": len(unique),
            "misses": len(misses),
            "cross_update_hits": len(cached),
            "resident_host_bytes": self.bytes,
            "policy": POLICY,
            "source_weights": self.weight_identity,
            "attention": self.scope[-1],
        }
        primary, *levels = zip(*restored, strict=True)
        return tuple(primary), [torch.cat(level) for level in levels]
