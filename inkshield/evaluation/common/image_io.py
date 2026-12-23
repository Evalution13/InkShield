from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def require_decodable(path):
    try:
        with Image.open(path) as image:
            image.load()
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot decode image {path}: {exc}") from exc


def list_images(root):
    root = Path(root)
    return {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def writer_from_relpath(rel_path):
    parts = Path(rel_path).parts
    if not parts:
        return ""
    return parts[0]


def writer_image_map(root, max_per_writer=0):
    root = Path(root)
    mapping = {}
    for writer_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        images = sorted(
            path
            for path in writer_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if max_per_writer and max_per_writer > 0:
            images = images[:max_per_writer]
        if images:
            mapping[writer_dir.name] = images
    return mapping


def flatten_writer_image_map(root, mapping):
    root = Path(root)
    records = []
    for writer, paths in sorted(mapping.items()):
        for path in paths:
            records.append((writer, path, path.relative_to(root).as_posix()))
    return records
