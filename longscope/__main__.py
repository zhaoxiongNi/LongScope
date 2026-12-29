"""Command line. Imports of optional GPU dependencies stay behind each command."""

import argparse
import json
from pathlib import Path

from .ranking import calibrate, decide


def demo():
    rows = [
        [0.75, 0.74, 0.66, 0.63, 0.6],
        [0.93, 0.71, 0.68, 0.61, 0.5],
    ]
    for prior in rows:
        result = decide(
            prior, lambda: [-2.0, 2.0, 0.0, 0.0, -1.0], alpha=0.01, threshold=0.04
        )
        print(json.dumps({"synthetic": True, **result}))


def main():
    p = argparse.ArgumentParser(prog="longscope", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Show two synthetic routing decisions")
    cal = sub.add_parser("calibrate", help="Fit on scored development queries")
    cal.add_argument("rows", type=Path)
    cal.add_argument("--budget", type=float, default=0.5)
    for name in ("build", "train-timing", "score-dev", "serve"):
        cmd = sub.add_parser(
            name,
            help={
                "build": "Index videos",
                "train-timing": "Fit a temporal candidate selector",
                "score-dev": "Score labeled development queries",
                "serve": "Start local HTTP search",
            }[name],
        )
        cmd.add_argument("--catalog", type=Path, required=True)
        cmd.add_argument("--index", type=Path, required=True)
        cmd.add_argument("--embedding", type=Path, required=True)
        if name == "train-timing":
            cmd.add_argument("--queries", type=Path, required=True)
            cmd.add_argument("--output", type=Path, required=True)
            cmd.add_argument("--epochs", type=int, default=12)
        if name in ("score-dev", "serve"):
            cmd.add_argument("--timing", type=Path, help="Temporal selector checkpoint")
            cmd.add_argument("--reranker", type=Path, required=True)
            cmd.add_argument(
                "--adapter", type=Path, help="Omit to score with the unadapted model"
            )
        if name == "score-dev":
            cmd.add_argument("--queries", type=Path, required=True)
            cmd.add_argument("--output", type=Path, required=True)
        if name == "serve":
            cmd.add_argument("--policy", type=Path, required=True)
            cmd.add_argument("--port", type=int, default=8052)
    args = p.parse_args()
    if args.cmd == "demo":
        demo()
    elif args.cmd == "calibrate":
        rows = json.loads(args.rows.read_bytes())
        print(json.dumps(calibrate(rows, args.budget), allow_nan=False, indent=2))
    elif args.cmd == "build":
        from .gallery import build

        build(args)
    elif args.cmd == "train-timing":
        from .temporal import train

        train(args)
    elif args.cmd == "score-dev":
        from .service import score_dev

        score_dev(args)
    else:
        from .service import serve

        serve(args)


if __name__ == "__main__":
    main()
