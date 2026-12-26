"""Load stereo images, match filenames, and store raw camera frames."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np


def read(path):
    image = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def pairs(left, right):
    def indexed(folder):
        files = {}
        for path in Path(folder).iterdir():
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                if path.stem in files:
                    raise ValueError(f"Duplicate filename stem: {path.stem}")
                files[path.stem] = path
        return files

    a, b = indexed(left), indexed(right)
    if not a or a.keys() != b.keys():
        raise ValueError(
            f"Unpaired files. Left only: {sorted(a.keys() - b.keys())}. Right only: {sorted(b.keys() - a.keys())}."
        )
    return [(a[key], b[key]) for key in sorted(a)]


def save_capture(directory, pair):
    """Publish a uniquely numbered capture only after both PNG files have been written."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(entry.name[5:])
        for entry in directory.iterdir()
        if entry.name.startswith("pair_")
        and entry.name[5:].isascii()
        and entry.name[5:].isdecimal()
    ]
    number = max(numbers, default=0) + 1
    with TemporaryDirectory(prefix=".capture-", dir=directory) as staging:
        prepared = Path(staging) / "pair"
        prepared.mkdir()
        for name, frame in zip(("left.png", "right.png"), pair):
            ok, encoded = cv.imencode(".png", frame)
            if not ok:
                raise ValueError(f"Cannot encode {name}")
            encoded.tofile(prepared / name)
        target = directory / f"pair_{number:06d}"
        while True:
            try:
                prepared.rename(target)
                return target
            except FileExistsError:
                number += 1
                target = directory / f"pair_{number:06d}"
