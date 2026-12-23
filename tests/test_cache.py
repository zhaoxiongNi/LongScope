import importlib.util
import unittest
from types import SimpleNamespace

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("Install PyTorch for cache checks")

import torch

from longscope.tower.cache import FrozenVideoFeatures, cpu_video_plan


class CacheTests(unittest.TestCase):
    def test_repeated_features_preserve_order(self):
        vision = torch.nn.Identity().eval()
        vision.dtype = torch.float32
        vision.spatial_merge_size = 2
        vision.config = SimpleNamespace(_attn_implementation="eager")
        vision.deepstack_visual_indexes = [0]
        calls = []

        def lookup(x, grid):
            calls.append(len(grid))
            out = x.mean(0, keepdim=True)
            return (out,), [out * 2]

        model = SimpleNamespace(visual=vision, get_video_features=lookup)
        cache = FrozenVideoFeatures(model, "test", 1)
        pixels = torch.tensor([1.0, 2.0, 1.0]).repeat_interleave(4)[:, None]
        grid = torch.tensor([[1, 2, 2]] * 3)
        cache.plan = cpu_video_plan(
            {"pixel_values_videos": pixels, "video_grid_thw": grid}
        )
        for _ in range(2):
            primary, deep = model.get_video_features(pixels, grid)
            self.assertEqual(torch.cat(primary).flatten().tolist(), [1.0, 2.0, 1.0])
            self.assertEqual(deep[0].flatten().tolist(), [2.0, 4.0, 2.0])
        self.assertEqual(calls, [1, 1])
        with self.assertRaises(ValueError):
            model.get_video_features(pixels, grid + 1)
