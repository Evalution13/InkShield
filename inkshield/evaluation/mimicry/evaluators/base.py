from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    writer: str
    rel_path: str


class WriterEvaluator:
    name = "base"

    def encode(self, records: Sequence[ImageRecord]):
        raise NotImplementedError
