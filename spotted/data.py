"""Camera-trap ReID datasets stored as one folder per individual.

Filenames start with ``<camera>_<yyyymmdd>_<hhmmss>_``, e.g.
``CAM114_20230926_021858_Spotted_hyeana_129230865.jpg``, which is where the
camera and timestamp of each image come from.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

# Folders holding images without an expert-assigned identity.
UNLABELLED_DIRS = {"unidentifiable", "no_id"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EPOCH = datetime(1970, 1, 1)


@dataclass
class Dataset:
    root: Path
    files: list[str]  # relative to root
    labels: np.ndarray  # (N,) identity index, images grouped by identity
    identities: list[str]  # identity folder name per label
    cameras: list[str]  # camera code per image
    timestamps: np.ndarray  # (N,) days since 1970-01-01

    def __len__(self) -> int:
        return len(self.files)

    def same_identity(self) -> np.ndarray:
        """(N, N) ground-truth pairwise matrix: 1 if two images show the same individual."""
        return (self.labels[:, None] == self.labels[None, :]).astype(np.float32)


def parse_filename(name: str) -> tuple[str, datetime]:
    camera, yyyymmdd, hhmmss = Path(name).stem.split("_")[:3]
    return camera, datetime.strptime(yyyymmdd + hhmmss, "%Y%m%d%H%M%S")


def load_dataset(root: str | Path) -> Dataset:
    """Load all labelled images under ``root``, sorted by identity then filename."""
    root = Path(root)
    identity_dirs = sorted(
        d for d in root.iterdir() if d.is_dir() and d.name.lower() not in UNLABELLED_DIRS
    )
    files, labels, cameras, timestamps = [], [], [], []
    for label, identity_dir in enumerate(identity_dirs):
        for f in sorted(identity_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            camera, taken = parse_filename(f.name)
            files.append(str(f.relative_to(root)))
            labels.append(label)
            cameras.append(camera)
            timestamps.append((taken - EPOCH).total_seconds() / 86400)
    return Dataset(
        root=root,
        files=files,
        labels=np.array(labels),
        identities=[d.name for d in identity_dirs],
        cameras=cameras,
        timestamps=np.array(timestamps),
    )
