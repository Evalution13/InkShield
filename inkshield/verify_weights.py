"""Verify the original Table 1 classifier checkpoints before loading them."""

import argparse
import hashlib
import sys
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resnet50", type=Path)
    parser.add_argument("deepwriter", type=Path)
    args = parser.parse_args()
    checksum_file = Path(__file__).resolve().parents[1] / "weights" / "SHA256SUMS.txt"
    expected = [line.split()[0] for line in checksum_file.read_text(encoding="utf-8").splitlines()]
    for path, digest in zip([args.resnet50, args.deepwriter], expected):
        if sha256(path) != digest:
            raise ValueError(f"incorrect checkpoint or Git LFS pointer: {path}; run git lfs pull or correct the path")
        print(f"{path}: SHA-256 verified")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
