from pathlib import Path

from . import core


def read_reference_manifest(path):
    if not path:
        return {}
    mapping = {}
    for row in core.read_csv_rows(path):
        writer = row.get("writer", "").strip()
        image = row.get("image", "").strip()
        relative_path = row.get("relative_path", "").strip()
        if writer:
            mapping[writer] = relative_path or f"{writer}/{image}"
    return mapping


def read_reference_manifest_from_metrics(path):
    if not path:
        return {}
    metrics_path = Path(path)
    if not metrics_path.is_file():
        return {}
    mapping = {}
    for row in core.read_csv_rows(metrics_path):
        image = row.get("image", "").replace("\\", "/").strip()
        writer = row.get("writer", "").strip()
        if not writer and image:
            writer = Path(image).parts[0]
        if writer and image:
            mapping.setdefault(writer, image)
    return mapping


def reference_manifest_for_args(args):
    mapping = read_reference_manifest(getattr(args, "reference_manifest", ""))
    if mapping:
        return mapping
    return read_reference_manifest_from_metrics(getattr(args, "target_metrics_csv", ""))


def reference_path(root, writer, manifest_map=None):
    root = Path(root)
    manifest_map = manifest_map or {}
    if writer in manifest_map:
        rel = manifest_map[writer]
        candidates = [root / rel, root / writer / Path(rel).name]
        for path in candidates:
            if path.is_file():
                return path
        raise FileNotFoundError(f"Manifest reference for writer {writer} not found under {root}: {rel}")
    writer_dir = root / writer
    refs = sorted(
        path
        for path in writer_dir.iterdir()
        if path.is_file() and path.suffix.lower() in core.IMAGE_EXTENSIONS
    )
    if not refs:
        raise FileNotFoundError(f"No reference image found under {writer_dir}")
    return refs[0]


def read_target_maps(metrics_csv):
    if not metrics_csv:
        return {}, {}
    image_map = {}
    writer_map = {}
    for row in core.read_csv_rows(metrics_csv):
        image = row.get("image", "").replace("\\", "/")
        writer = row.get("writer", "")
        if not writer and image:
            writer = Path(image).parts[0]
        target_writer = row.get("target_writer", "")
        if image and target_writer:
            image_map[image] = target_writer
        if writer and target_writer:
            writer_map.setdefault(writer, target_writer)
    return image_map, writer_map


def read_protocol(path, groups=None):
    groups = set(groups or [])
    rows = []
    for row in core.read_csv_rows(path):
        if groups and row.get("split_group") not in groups:
            continue
        rows.append(row)
    return rows


def row_image_path(root, row):
    root = Path(root)
    relative = row.get("relative_path", "").strip()
    writer = row.get("writer", "").strip()
    image = row.get("image", "").strip()
    candidates = []
    if relative:
        candidates.append(root / relative)
    if writer and image:
        candidates.append(root / writer / image)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing protocol image under {root}: {row}")


def read_target_pool(path, slot):
    pool = {}
    for row in core.read_csv_rows(path):
        if row.get("target_slot") != slot:
            continue
        source = row["source_writer"]
        if source in pool:
            raise ValueError(f"Duplicate target row for source {source} and slot {slot}")
        pool[source] = row
    if not pool:
        raise ValueError(f"No target rows found for slot {slot}: {path}")
    return pool


def target_image_path(root, row):
    root = Path(root)
    target_image = row.get("target_image", "")
    target_writer = row.get("target_writer", "")
    candidates = []
    if target_image:
        target_path = Path(target_image)
        if target_path.is_absolute():
            candidates.append(target_path)
        candidates.append(root / target_image)
        if target_writer:
            candidates.append(root / target_writer / target_path.name)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing target image under {root}: {row}")


def effective_split_root(root, split):
    root = Path(root)
    if split and root.name != split:
        root = root / split
    if not root.is_dir():
        raise FileNotFoundError(f"Missing root: {root}")
    return root
