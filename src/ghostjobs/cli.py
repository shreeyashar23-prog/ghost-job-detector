"""Command line entry point: ``ghostjobs collect | analyze | dashboard | all``."""
from __future__ import annotations

import argparse
import json
import logging


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ghostjobs", description=__doc__)
    p.add_argument("command", choices=["collect", "analyze", "dashboard", "all"])
    p.add_argument("--config", default="companies.yaml")
    p.add_argument("--warehouse", default="data/warehouse")
    p.add_argument("--out", default="data/outputs")
    p.add_argument("--site", default="docs")
    p.add_argument("--date", default=None, help="snapshot date (YYYY-MM-DD), default today UTC")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")

    if a.command in ("collect", "all"):
        from .collect import run

        print(json.dumps(run(a.config, a.warehouse, a.date), indent=2))
    if a.command in ("analyze", "dashboard", "all"):
        from .pipeline import analyze

        res = analyze(a.warehouse, a.out)
        print(json.dumps({k: res["metrics"][k] for k in ("as_of", "n_postings", "n_labelled",
                                                         "lightgbm", "logistic_baseline")}, indent=2))
        if a.command in ("dashboard", "all"):
            from .dashboard import build

            print("dashboard ->", build(res, a.site))


if __name__ == "__main__":
    main()
