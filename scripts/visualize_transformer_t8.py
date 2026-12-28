"""T.8: public aggregates by default, optional private in-memory development view."""
import argparse
import json
from pathlib import Path

from experiments.attention_t8 import DOCS, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "selection", "archive"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--report", action="store_true", help="Only write aggregate JSON to stdout")
    args = parser.parse_args()
    paths = args.models, args.selection, args.archive
    if any(paths) and not all(paths):
        parser.error("Supply all three development inputs or none")
    try:
        if all(paths):
            report, sessions = run(*paths, interactive=not args.report)
        else:
            report = json.loads((DOCS/"transformer_t8_results.json").read_text())
            sessions = {}
        if args.report:
            print(json.dumps(report, allow_nan=False, sort_keys=True))
        else:
            from experiments.attention_view_t8 import show
            show(report, sessions)
    except Exception as error:
        parser.exit(1, f"T.8 aborted ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
