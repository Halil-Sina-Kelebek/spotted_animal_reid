"""Camera-trap ReID datasets stored as one folder per individual.

Filenames start with ``<camera>_<yyyymmdd>_<hhmmss>_``, e.g.
``CAM114_20230926_021858_Spotted_hyeana_129230865.jpg``, which is where the
camera and timestamp of each image come from.

Photos showing several animals are split by preprocessing into one crop per animal, suffixed
``_HYENA1``, ``_HYENA2``, ... (for every species). Every crop of such a photo is filed in the folder
of each animal identified in it, because which crop shows which animal is unknown, so the crops carry
unreliable labels. ``load_dataset(..., drop_multi_animal_crops=True)`` leaves them out.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

# Folders holding images without an expert-assigned identity.
UNLABELLED_DIRS = {"unidentifiable", "no_id"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EPOCH = datetime(1970, 1, 1)
# Filename stem of one animal's crop from a photo with several animals (spotted.preprocess).
MULTI_ANIMAL_CROP = re.compile(r"_HYENA\d+$")


def is_multi_animal_crop(name: str) -> bool:
    return MULTI_ANIMAL_CROP.search(Path(name).stem) is not None


@dataclass
class Dataset:
    root: Path
    files: list[str]  # relative to root
    labels: np.ndarray  # (N,) identity index, images grouped by identity
    identities: list[str]  # identity folder name per label (some may have no images left after filtering)
    cameras: list[str]  # camera code per image
    timestamps: np.ndarray  # (N,) days since 1970-01-01
    dropped: list[str] = field(default_factory=list)  # labelled images left out (multi-animal crops)

    def __len__(self) -> int:
        return len(self.files)

    def same_identity(self) -> np.ndarray:
        """(N, N) ground-truth pairwise matrix: 1 if two images show the same individual."""
        return (self.labels[:, None] == self.labels[None, :]).astype(np.float32)


def parse_filename(name: str) -> tuple[str, datetime]:
    camera, yyyymmdd, hhmmss = Path(name).stem.split("_")[:3]
    return camera, datetime.strptime(yyyymmdd + hhmmss, "%Y%m%d%H%M%S")


def load_dataset(root: str | Path, drop_multi_animal_crops: bool = False) -> Dataset:
    """Load all labelled images under ``root``, sorted by identity then filename.

    With ``drop_multi_animal_crops``, crops from photos with several animals (``*_HYENA<N>``) are left out
    and listed in ``Dataset.dropped``; identity labels still index every identity folder.
    """
    root = Path(root)
    identity_dirs = sorted(
        d for d in root.iterdir() if d.is_dir() and d.name.lower() not in UNLABELLED_DIRS
    )
    files, labels, cameras, timestamps, dropped = [], [], [], [], []
    for label, identity_dir in enumerate(identity_dirs):
        for f in sorted(identity_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if drop_multi_animal_crops and is_multi_animal_crop(f.name):
                dropped.append(str(f.relative_to(root)))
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
        dropped=dropped,
    )
