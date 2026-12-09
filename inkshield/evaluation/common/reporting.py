import csv
import math
from pathlib import Path


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{key}: {value}" for key, value in values.items()) + "\n", encoding="utf-8")


def finite_float(value):
    if value in ("", None):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def mean(values):
    values = [finite_float(value) for value in values]
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else ""


def median(values):
    values = sorted(value for value in (finite_float(value) for value in values) if value is not None)
    if not values:
        return ""
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def population_std(values):
    values = [value for value in (finite_float(value) for value in values) if value is not None]
    if not values:
        return ""
    mu = sum(values) / len(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / len(values))
