"""Generate or verify the synthetic-only 8.C8 B1 package. No device or Studio access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from experiments.corpus_fixture import CONTRACT, export
from experiments.corpus_exchange import check_isolation, directory, load_package, require
from experiments.corpus_scoring import read_outputs, score

REVISION = "725cfe74ae4a7095011916dbc2db8f887150abd3"
DOCUMENT = "docs/recognition/corpus_exchange_v1.md"
PACKAGE = "fabbde5d1926e7abcdf1f2150ba5b10637da8c35874eb26ae94506d5c1af42b9"
PROFILE = "21eafc324c0079e78c1b854797bc55f9a7d4687d8a1055aa060b33f37481317b"
HYPOTHESES = "62da94227ba2c9a4404dc4a7732d2cdeeb995e93a2fc48ca17f21fef20a4269f"


def contract():
    repo = Path(__file__).resolve().parents[1]
    path = repo / DOCUMENT
    if path.exists():
        require(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == CONTRACT,
                "Contract revision mismatch")
    raw = subprocess.check_output(["git", "show", f"{REVISION}:{DOCUMENT}"],
                                  cwd=repo,
                                  stderr=subprocess.DEVNULL)
    require(sha256(raw).hexdigest() == CONTRACT, "Contract revision mismatch")


def verify(root):
    root = directory(root, ["package", "fixture"])
    batch = load_package(root/"package", PACKAGE)
    check_isolation(batch)
    result = score(batch, read_outputs(root/"fixture", batch, pins=(PROFILE, HYPOTHESES)))
    require((result["S"], result["D"], result["I"], result["N"], result["spoken"],
             result["exact"], result["no_path"]) == (1, 3, 2, 12, 6, 1, 1))
    require(result["controls"]["combined"] == dict(samples=240000, false_digits=2, per_minute=8))
    return dict(contract_sha256=CONTRACT, package_sha256=PACKAGE, profile_sha256=PROFILE,
                hypotheses_sha256=HYPOTHESES, role=batch.role, scores=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "verify"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        contract()
        if args.action == "generate":
            require(export(args.root) == PACKAGE, "Non-reproducible package")
        print(json.dumps(verify(args.root), sort_keys=True, allow_nan=False))
    except FileExistsError:
        parser.error("Destination already exists. Choose a new private directory.")
    except subprocess.CalledProcessError:
        parser.error("Pinned document unavailable. Fetch the reviewed A commit first.")
    except (ValueError, OSError):
        parser.error("Conformance failed. Check contract, paths and input integrity.")


if __name__ == "__main__":
    main()
