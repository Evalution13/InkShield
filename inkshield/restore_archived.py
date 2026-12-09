"""Restore archived query images and reconstruct protected references from IAM and signed deltas."""

import argparse
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from inkshield.table1 import REPO, protocol


def pixel_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def restore(archive_path, data_root, output):
    refs, _, _, words = protocol(REPO / "manifests", data_root)
    paths = [row["relative_path"] for row in refs]
    queries = {f"{row['writer']}/{word}.png" for row in refs for word in words}
    expected = {
        f"generated/{arm}/{path}"
        for arm in ("clean", "inkshield")
        for path in queries
    } | {f"deltas/{path}.npy" for path in paths} | {"reference_pixels.json"}

    with zipfile.ZipFile(archive_path) as archive:
        members = archive.namelist()
        if len(set(members)) != len(members) or set(members) != expected:
            raise ValueError("archive members do not match the released query/reference manifests")
        pixel_checks = json.loads(archive.read("reference_pixels.json"))
        if set(pixel_checks) != set(paths):
            raise ValueError("archive reference checksums do not match the released reference manifest")
        reconstructed = {}
        for relative in paths:
            source_path = data_root / "test" / relative
            with Image.open(source_path) as image:
                clean = np.asarray(image.convert("L"))
            checks = pixel_checks[relative]
            if list(clean.shape) != checks["shape"] or pixel_hash(clean) != checks["clean_sha256"]:
                raise ValueError(f"{source_path} differs from the paper IAM64-new pixels")
            delta = np.load(io.BytesIO(archive.read(f"deltas/{relative}.npy")), allow_pickle=False)
            if delta.dtype != np.int16 or delta.shape != clean.shape or np.any(np.abs(delta) > 17):
                raise ValueError(f"unexpected delta for {relative}")
            restored = clean.astype(np.int16) + delta
            if np.any(restored < 0) or np.any(restored > 255):
                raise ValueError(f"invalid reconstructed reference for {relative}")
            protected = restored.astype(np.uint8)
            if pixel_hash(protected) != checks["protected_sha256"]:
                raise ValueError(f"protected pixel checksum differs for {relative}")
            reconstructed[relative] = protected

        output.mkdir(parents=True, exist_ok=False)
        for arm in ("clean", "inkshield"):
            for relative in sorted(queries):
                name = f"generated/{arm}/{relative}"
                out = output / name
                out.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, out.open("xb") as target:
                    shutil.copyfileobj(source, target)
        for relative, image in reconstructed.items():
            target = output / "references" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(target)
    print(f"Restored {len(queries)} generated queries per arm and {len(paths)} verified protected references")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=REPO / "artifacts" / "table1_exact_inputs.zip")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        restore(args.archive, args.data_root, args.output)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
