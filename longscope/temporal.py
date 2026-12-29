"""Learn which retrieved windows contain a complete event, before VLM scoring."""

import json

import numpy as np
import torch
from torch import nn

from .gallery import normalize
from .ranking import GRID


def features(units, q, ix, prior, duration, words):
    """One query vs 20 windows. All axial features preserve time order."""
    ix = np.asarray(ix)
    ids, win = np.divmod(ix, len(GRID))
    left, right = np.asarray(GRID)[win].T
    t = np.arange(24)
    inside = (t >= left[:, None]) & (t < right[:, None])
    before = t == left[:, None] - 1
    after = t == right[:, None]
    unique, inv = np.unique(ids, return_inverse=True)
    bank = normalize(units[unique])
    s = (bank @ normalize(q))[inv]
    z = (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True).clip(0.01)
    changes = np.zeros_like(s)
    changes[:, 1:] = 1 - (bank[:, 1:] * bank[:, :-1]).sum(-1)[inv]
    temporal = np.stack((z, changes, inside, before, after), 1)
    length = right - left
    mean = (inside * z).sum(1) / length
    peak = np.where(inside, z, -10).max(1)
    side = ((before | after) * z).sum(1) / (before | after).sum(1)
    seconds = length * duration[ids] / 24
    scalars = np.stack(
        (
            np.log(length / 4),
            np.log(seconds / 30),
            np.log(np.maximum(words, 1) / 40) * np.ones(len(ix)),
            (prior - prior.max()) * 40,
            mean,
            peak,
            mean - side,
            (s.max(1) - s.max()) * 25,
        ),
        1,
    )
    return temporal.astype("f"), scalars.astype("f")


class Timing(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(5, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(12, 12, 3, padding=1),
            nn.SiLU(),
        )
        self.score = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x, v):
        y = self.conv(x)
        mask = x[:, 2:3]
        pooled = (y * mask).sum(-1) / mask.sum(-1)
        return self.score(torch.cat((pooled, y.amax(-1), v), 1)).flatten()


def targets(ix, src, truth):
    ids, windows = np.divmod(ix, len(GRID))
    a, b = np.asarray(GRID)[windows].transpose(2, 0, 1) / 24
    l, r = truth.T[:, :, None]
    return (
        (ids == src[:, None])
        * np.maximum(0, np.minimum(b, r) - np.maximum(a, l))
        / (np.maximum(b, r) - np.minimum(a, l))
    )


def fit(x, v, y, epochs=12):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(1228)
    net = Timing()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    target = torch.softmax(y * 10, dim=1)
    keep = torch.where(y.amax(1) > 0.1)[0]
    if not len(keep):
        raise ValueError("no trainable windows")
    for epoch in range(epochs):
        for idx in keep[torch.randperm(len(keep))].split(64):
            pred = net(x[idx].flatten(0, 1), v[idx].flatten(0, 1)).reshape(len(idx), -1)
            loss = -(target[idx] * pred.log_softmax(1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
    return net.eval()


def training_data(gallery, encode, items):
    """Read train-only labels in seconds, keeping all candidates of a query together."""
    if not items or any(item.get("split") != "train" for item in items):
        raise ValueError("Supply only training queries")
    rows = []
    for item in items:
        key, start, end = item["truth"]
        text = item["query"]
        duration = gallery.videos[key][1]
        if not text.strip() or not 0 <= start < end <= duration:
            raise ValueError("Invalid query or time span")
        q = encode(text)
        scores, ix = gallery.candidates(q, 20)
        x, v = gallery.window_features(q, text, scores, ix)
        truth = np.array([[start, end]]) / duration
        y = targets(ix[None], np.array([gallery.ids.index(key)]), truth)[0]
        rows.append((x, v, y))
    return tuple(torch.from_numpy(np.stack(t)).float() for t in zip(*rows))


def select(net, x, v):
    """Keep the best five, then restore retrieval order for margin calibration."""
    with torch.inference_mode():
        quality = net(torch.from_numpy(x), torch.from_numpy(v)).numpy()
    if not np.isfinite(quality).all():
        raise ValueError("Non-finite timing prediction")
    return np.sort(np.argsort(-quality, kind="stable")[:5])


def save(net, path, embedding):
    with path.open("xb") as f:
        torch.save({"embedding": embedding, "grid": GRID, "state": net.state_dict()}, f)


def restore(path, embedding):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["grid"] != GRID or data["embedding"] != embedding:
        raise ValueError("Window grid or embedding model mismatch")
    net = Timing()
    net.load_state_dict(data["state"])
    return net.eval()


def train(args):
    from .gallery import Encoder, Gallery

    if args.output.exists():
        raise FileExistsError(args.output)
    items = json.loads(args.queries.read_bytes())
    gallery = Gallery.load(args)
    encoder = Encoder(args.embedding)
    net = fit(*training_data(gallery, encoder.query, items), epochs=args.epochs)
    save(net, args.output, gallery.embedding)
