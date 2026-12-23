"""Fingerprint the style and Laplace inputs before reusing a generation directory."""

import hashlib
import json


def condition_fingerprint(style_root, laplace_root, keys, selection):
    digest = hashlib.sha256()
    digest.update(json.dumps(selection, ensure_ascii=False).encode("utf-8"))
    for key in sorted(set(keys)):
        digest.update(json.dumps(key, ensure_ascii=False).encode("utf-8"))
        for root in (style_root, laplace_root):
            file_digest = hashlib.sha256()
            with (root / key).open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    file_digest.update(block)
            digest.update(file_digest.digest())
    return digest.hexdigest()


def check_condition_run(output, fingerprint):
    output.mkdir(parents=True, exist_ok=True)
    record = output / "reference_conditions.json"
    expected = {"version": 1, "sha256": fingerprint}
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"{output}: reference conditions changed; choose a fresh output directory")
        return
    if any(path.is_file() for path in output.rglob("*.png")):
        raise ValueError(f"{output}: existing images lack a reference-condition record; choose a fresh output directory")
    with record.open("x", encoding="utf-8") as handle:
        json.dump(expected, handle, sort_keys=True)
        handle.write("\n")
