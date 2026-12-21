"""Trusted local C-pilot5-v1 verifier. Operator chooses the Studio registry."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    # Absolute script entry point for a trusted operator running Python -I.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.corpus_pilot5 import verify
from speech_processing.data.corpus_pilot import PROFILE
from speech_processing.data.corpus_store import CorpusStore


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid verifier arguments.\n")


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error("Duplicate argument.")
        setattr(namespace, self.dest, values)


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False, add_help=False)
    parser.add_argument("--registry", required=True, type=Path, action=Once)
    parser.add_argument("--package", required=True, type=Path, action=Once)
    parser.add_argument("--package-sha256", required=True, action=Once)
    args = parser.parse_args(argv)
    try:
        if not args.registry.is_absolute() or args.registry.resolve(strict=True) != args.registry:
            raise ValueError
        verify(CorpusStore(args.registry), args.package, args.package_sha256)
    except Exception:
        # No paths, identities, hashes or transcript fragments in error logs.
        print("Studio did not confirm this pilot snapshot.", file=sys.stderr)
        return 1
    print(json.dumps(dict(profile=PROFILE, package_sha256=args.package_sha256, ok=True),
                     separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
