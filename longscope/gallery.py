"""The natural-video index uses a frozen base encoder, independent of tower training."""

import numpy as np

from .ranking import GRID, interval
from .snapshot import embedding_code, snapshot_id
from .video import catalog, digest, sample


def normalize(vectors):
    x = np.asarray(vectors, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("Invalid feature norm")
    return np.ascontiguousarray(x / norm)


class Encoder:
    def __init__(self, folder):
        import torch
        from transformers import AutoTokenizer

        cls = embedding_code(folder).Qwen3VLForEmbedding
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        wrapper, info = cls.from_pretrained(
            folder,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            output_loading_info=True,
        )
        if info["missing_keys"] or info["unexpected_keys"]:
            raise ValueError("Unexpected embedding model weights")
        self.net = wrapper.model.cuda().eval()

    def prompt(self, text, instruction="Represent the user's input."):
        import torch

        s = (
            f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{text}"
            "<|im_end|>\n<|im_start|>assistant\n<|endoftext|>"
        )
        return torch.tensor(
            [self.tokenizer.encode(s, add_special_tokens=False)], device="cuda"
        )

    def query(self, text):
        import torch

        ids = self.prompt(
            text, "Retrieve a video segment showing the described action."
        )
        with torch.inference_mode():
            y = self.net.language_model(input_ids=ids, use_cache=False)
            return normalize(y.last_hidden_state[0, -1].float().cpu().numpy())

    def units(self, frames):
        import torch

        # 24 two-frame tubelets, 16x16 spatial patches and 2x2 spatial merge.
        with torch.inference_mode():
            x = torch.from_numpy(frames).cuda().float() / 127.5 - 1
            patches = (
                x.reshape(24, 2, 6, 2, 16, 10, 2, 16, 3)
                .permute(0, 2, 5, 3, 6, 8, 1, 4, 7)
                .reshape(-1, 1536)
            )
            grid = torch.tensor([[1, 12, 20]], device="cuda").repeat(24, 1)
            primary, deep = self.net.get_video_features(patches, grid)
            text = (
                "<0.2 seconds><|vision_start|>"
                + "<|video_pad|>" * 60
                + "<|vision_end|>"
            )
            ids = self.prompt(text).repeat(24, 1)
            pos = self.net.get_rope_index(ids, video_grid_thw=grid)[0]
            mask = ids == self.net.config.video_token_id
            emb = self.net.get_input_embeddings()(ids)
            emb[mask] = torch.cat(primary)
            out = self.net.language_model(
                inputs_embeds=emb,
                position_ids=pos,
                visual_pos_masks=mask,
                deepstack_visual_embeds=deep,
                use_cache=False,
            )
            return normalize(out.last_hidden_state[:, -1].float().cpu().numpy())


def build(args):
    videos = catalog(args.catalog)
    encoder = Encoder(args.embedding)
    dense = [
        encoder.units(sample(path, 0, duration, 48, (320, 192)))
        for path, duration in videos.values()
    ]
    with args.index.open("xb") as out:
        np.savez(
            out,
            dense=np.stack(dense),
            catalog=digest(args.catalog),
            embedding=snapshot_id(args.embedding),
            ids=list(videos),
        )


class Gallery:
    def __init__(self, videos, dense, *, temporal=False):
        self.units = dense if temporal else None
        self.timing = None
        self.videos = videos
        self.ids = list(videos)
        if dense.shape != (len(videos), 24, 2048):
            raise ValueError("Expected 24 units per video and 2048 features per unit")
        pool = np.zeros((len(GRID), 24), np.float32)
        for j, (a, b) in enumerate(GRID):
            pool[j, a:b] = 1 / (b - a)
        self.matrix = normalize((pool @ normalize(dense)).reshape(-1, 2048))

    @classmethod
    def load(cls, args):
        videos = catalog(args.catalog)
        with np.load(args.index, allow_pickle=False) as data:
            if (
                str(data["catalog"]) != digest(args.catalog)
                or data["ids"].tolist() != list(videos)
                or str(data["embedding"]) != snapshot_id(args.embedding)
            ):
                raise ValueError("Catalog or model changed. Rebuild the index.")
            checkpoint = getattr(args, "timing", None)
            gallery = cls(
                videos,
                data["dense"],
                temporal=checkpoint is not None
                or getattr(args, "cmd", None) == "train-timing",
            )
            gallery.embedding = str(data["embedding"])
        if checkpoint is not None:
            from .temporal import restore

            gallery.timing = restore(checkpoint, gallery.embedding)
        return gallery

    def candidates(self, query, count):
        scores = self.matrix @ normalize(query)
        return scores, np.argsort(-scores, kind="stable")[:count]

    def window_features(self, query, text, scores, indices):
        from .temporal import features

        if not text.strip() or self.units is None:
            raise ValueError(
                "Temporal selection requires query text and frame features"
            )
        durations = np.array([v[1] for v in self.videos.values()])
        return features(
            self.units, query, indices, scores[indices], durations, len(text.split())
        )

    def recall(self, query, text=""):
        scores, indices = self.candidates(query, 20 if self.timing is not None else 5)
        if self.timing is not None:
            from .temporal import select

            indices = indices[
                select(self.timing, *self.window_features(query, text, scores, indices))
            ]
        windows = []
        for i in indices.tolist():
            source, w = divmod(i, len(GRID))
            key = self.ids[source]
            a, b = interval(w, self.videos[key][1])
            windows.append({"video_id": key, "start": a, "end": b})
        return windows, scores[indices].tolist()
