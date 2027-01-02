"""Window geometry, score fusion and source-grouped development calibration."""

from collections.abc import Callable, Iterable, Sequence
from hashlib import sha256
from math import floor, isfinite

# Include the final window even when the stride does not divide the span.
GRID = tuple(
    (i, i + width)
    for width, stride in ((2, 1), (4, 2), (6, 2), (8, 3), (12, 4), (16, 4))
    for i in sorted(set(range(0, 25 - width, stride)) | {24 - width})
)
ALPHAS = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)


def interval(index: int, duration: float) -> tuple[float, float]:
    if not 0 <= index < len(GRID) or not isfinite(duration) or duration <= 0:
        raise ValueError("Invalid window or duration")
    a, b = GRID[index]
    # Avoid tiny floating-point overshoots at the final frame.
    return a * duration / 24, duration if b == 24 else b * duration / 24


def tiou(a: Sequence[float], b: Sequence[float]) -> float:
    if not all(isfinite(x) for x in (*a, *b)) or not (
        0 <= a[0] < a[1] and 0 <= b[0] < b[1]
    ):
        raise ValueError("Expected finite, ordered intervals")
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    return overlap / (max(a[1], b[1]) - min(a[0], b[0]))


def gap(prior: Sequence[float]) -> float:
    if (
        len(prior) != 5
        or not all(map(isfinite, prior))
        or list(prior) != sorted(prior, reverse=True)
    ):
        raise ValueError("Supply five finite coarse scores in retrieval order")
    return float(prior[0]) - float(prior[1])


def fuse(prior: Sequence[float], delta: Sequence[float], alpha: float) -> int:
    gap(prior)
    if len(delta) != len(prior) or not isfinite(alpha) or alpha < 0:
        raise ValueError("Score count or fusion weight is invalid")
    scores = [p + alpha * d for p, d in zip(prior, delta, strict=True)]
    if not all(map(isfinite, scores)):
        raise ValueError("Non-finite fused score")
    return max(range(len(scores)), key=scores.__getitem__)


def decide(
    prior: Sequence[float],
    score: Callable[[], Iterable[float]],
    *,
    alpha: float,
    threshold: float,
    mode: str = "cascade",
) -> dict:
    """Route a query by retrieval margin and score candidates on demand."""
    margin = gap(prior)
    if mode not in ("coarse", "serial", "batch", "cascade"):
        raise ValueError("Unknown retrieval mode")
    if not all(isfinite(x) and x >= 0 for x in (alpha, threshold)):
        raise ValueError("Invalid routing policy")
    run = mode in ("serial", "batch") or (mode == "cascade" and margin <= threshold)
    delta = list(score()) if run else []
    return {
        "rank": fuse(prior, delta, alpha) if run else 0,
        "gap": margin,
        "scored": len(delta),
        "delta": delta,
        "prior": list(prior),
    }


def quantile(values, q):
    ordered = sorted(values)
    pos = (len(values) - 1) * q
    i = floor(pos)
    return ordered[i] + (ordered[min(i + 1, len(values) - 1)] - ordered[i]) * (pos - i)


def fit(rows, budget):
    def hits(alpha):
        return sum(r["hit"][fuse(r["prior"], r["delta"], alpha)] for r in rows)

    return {
        "alpha": max(ALPHAS, key=hits),
        "threshold": quantile([gap(r["prior"]) for r in rows], budget),
    }


def calibrate(rows: list[dict], budget: float = 0.5) -> dict:
    """Estimate out-of-fold hits and separately fit a deployment policy on all rows."""
    if not 0 <= budget <= 1:
        raise ValueError("Expected a call fraction from 0 to 1")
    for row in rows:
        if not isinstance(row["source"], str) or not row["source"]:
            raise ValueError("Every query needs a source cluster")
        if len(row["hit"]) != 5 or not all(type(x) is bool for x in row["hit"]):
            raise ValueError("Expected five boolean relevance labels")
    sources = {r["source"] for r in rows}
    if len(sources) < 5:
        raise ValueError("Five distinct source groups are required")
    groups = sorted(sources, key=lambda s: sha256(("188|" + s).encode()).digest())
    folds = {s: i % 5 for i, s in enumerate(groups)}
    report = {
        "n": len(rows),
        "coarse": 0,
        "full": 0,
        "cascade": 0,
        "calls": 0,
        "fold_policies": [],
    }
    for k in range(5):
        train = [r for r in rows if folds[r["source"]] != k]
        policy = fit(train, budget)
        report["fold_policies"].append(policy)
        for r in rows:
            if folds[r["source"]] != k:
                continue
            outcome = decide(r["prior"], lambda r=r: r["delta"], **policy)
            full = fuse(r["prior"], r["delta"], policy["alpha"])
            report["coarse"] += r["hit"][0]
            report["full"] += r["hit"][full]
            report["cascade"] += r["hit"][outcome["rank"]]
            report["calls"] += int(outcome["scored"] > 0)
    return {"policy": fit(rows, budget), "out_of_fold": report}
