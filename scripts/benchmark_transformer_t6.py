"""Print aggregate development metrics only. No checkpoint or per-clip output."""
import argparse
import json
from pathlib import Path

from experiments.transformer_development import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "selection", "archive"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args.models, args.selection, args.archive)
        print(json.dumps(report, allow_nan=False, sort_keys=True))
    except Exception as error:
        parser.exit(1, f"T.6 aborted ({type(error).__name__}); no report.\n")


if __name__ == "__main__":
    main()
