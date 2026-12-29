"""Check a local aggregate snapshot and recompute derived metrics."""

import argparse
import hashlib
import json
from pathlib import Path

# Pin the normalized aggregate values, allowing changes to whitespace and key order.
SNAPSHOT_SHA256 = "8013893c159b767ad8b8926463c749de43ba2aa70463f9d5d53a67162fdf2988"


def check(condition, label):
    if not condition:
        raise ValueError(label)


def unique_object(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def change(new, old):
    return (new / old - 1) * 100


def verify(data):
    dev = data["development"]
    held = data["internal_holdout"]
    for name, split in [("Development", dev), ("Internal holdout", held)]:
        n = split["queries"]
        before, after = split["retriever_hits"], split["lora_fusion_hits"]
        check(0 <= before <= n and 0 <= after <= n, name)
        print(
            f"{name}: {before}/{n} ({before / n:.2%}) -> {after}/{n} ({after / n:.2%}), "
            f"{100 * (after - before) / n:+.2f} pp"
        )

    check(
        held["gains"] - held["losses"]
        == held["lora_fusion_hits"] - held["retriever_hits"],
        "paired changes do not reconcile",
    )
    n, k = dev["queries"], dev["candidates"]
    zero = dev["zero_shot_fusion_hits"]
    check(max(zero, dev["lora_fusion_hits"]) <= dev["covered"] <= n, "top-k ceiling")
    print(
        f"Development zero-shot fusion: {zero}/{n} ({zero / n:.2%}), "
        f"LoRA difference {dev['lora_fusion_hits'] - zero:+d} hits"
    )
    alt = dev["window_selection"]
    check(alt["hits"] <= alt["covered"] <= n, "alternative top-k ceiling")
    print(
        f"Top-{k} misses: {n - dev['covered']}, window selection changes coverage by "
        f"{alt['covered'] - dev['covered']:+d} and hits by {alt['hits'] - dev['lora_fusion_hits']:+d}"
    )

    diag = data["same_video_diagnostic"]
    check(diag["sources"] <= diag["queries"] <= dev["covered"], "diagnostic subset")
    check(
        diag["queries"] <= diag["window_pairs"] <= diag["queries"] * (k * k // 4),
        "impossible positive-negative pair count",
    )
    arms = diag["arms"]
    for name, row in arms.items():
        check(0 <= row["top1_hits"] <= diag["queries"], name)
    delta = arms["lora"]["query_macro_pct"] - arms["zero_shot"]["query_macro_pct"]
    print(f"Same-video ranking difference from rounded means: {delta:+.2f} pp")

    route = data["offline_routing"]
    check(route["candidate_scores"] == k * route["routed_queries"], "candidate count")
    print(
        f"Routed: {route['routed_queries']}/{n}, "
        f"candidate scores avoided: {n * k - route['candidate_scores']}/{n * k}"
    )
    http = data["http"]["arms"]
    for name, row in http.items():
        check(row["requests"] == row["decodable_clips"] == n, f"{name} deliveries")
        check(row["errors"] == row["abstentions"] == 0, f"{name} failures")
        routed = route["routed_queries"] if name == "cascade" else n
        check(row["routed_queries"] == routed, f"{name} routing")
        check(
            row["forwards"] == routed * (k if name == "serial" else 1),
            f"{name} forwards",
        )
        expected = route["hits"] if name == "cascade" else dev["lora_fusion_hits"]
        check(row["hits"] == expected, f"{name} hit count")
        check(0 < row["p50_seconds"] <= row["p95_seconds"], f"{name} percentiles")

    cascade = http["cascade"]
    for name in ("serial", "batch"):
        base = http[name]
        gain = change(cascade["requests_per_second"], base["requests_per_second"])
        print(
            f"Cascade vs {name} from rounded rates: {gain:+.1f}% throughput, "
            f"{cascade['hits'] - base['hits']:+d} hits"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", nargs="?", type=Path, help="Local aggregate JSON file")
    args = parser.parse_args()
    path = args.snapshot or Path(__file__).with_name("summary.json")
    if not path.is_file():
        parser.error("Supply a local snapshot. Private aggregates are not distributed.")
    data = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    canonical = json.dumps(data, sort_keys=True, allow_nan=False).encode()
    check(hashlib.sha256(canonical).hexdigest() == SNAPSHOT_SHA256, "snapshot mismatch")
    verify(data)
    print("Aggregate checks passed. No model or dataset was loaded.")


if __name__ == "__main__":
    main()
