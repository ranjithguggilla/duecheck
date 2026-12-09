"""Command line: duecheck fetch | run | score | monitor | app."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import Paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="duecheck", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download the UCI workbook from the pinned commit and verify it")
    f.add_argument("--from-file", type=Path, help="copy a local copy of the workbook instead of cloning")
    r = sub.add_parser("run", help="load, profile, contract, train, calibrate, price, segment, monitor, chart")
    r.add_argument("--bootstrap", type=int, default=1000)
    s = sub.add_parser("score", help="score one account given as JSON in staging field names")
    s.add_argument("--json", required=True)
    a = sub.add_parser("app", help="serve the scoring and monitoring pages")
    a.add_argument("--port", type=int, default=5001)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    paths = Paths()

    if args.command == "fetch":
        from .fetch import fetch

        print(fetch(paths, args.from_file))
    elif args.command == "run":
        from .pipeline import run

        out = run(paths, reps=args.bootstrap)
        sel, dec = out["selection"], out["decision"]
        print(f"champion {sel['champion']} (best {sel['best']}), calibration {out['calibration']['choice']}")
        print(f"policy {dec['policy']}, saving vs approve-all NT${dec['saving_vs_approve_all']:,}")
    elif args.command == "score":
        from .service import load, score_one

        print(json.dumps(score_one(load(paths), json.loads(args.json)), indent=2))
    elif args.command == "app":
        import uvicorn

        from .app import build_app

        uvicorn.run(build_app(paths), host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
