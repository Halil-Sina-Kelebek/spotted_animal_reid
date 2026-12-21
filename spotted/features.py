"""Frozen ReID backbone features (MegaDescriptor-L-384, MiewID-msv3)."""

from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageFile
from tqdm import tqdm

from spotted.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

BACKBONES = ("megad", "miewid")


def load_backbone(name: str) -> tuple[torch.nn.Module, T.Compose]:
    if name == "megad":
        import timm

        model = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", pretrained=True)
        transform = T.Compose([
            T.Resize((384, 384)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
    elif name == "miewid":
        from transformers import AutoModel

        model = AutoModel.from_pretrained("conservationxlabs/miewid-msv3", trust_remote_code=True)
        transform = T.Compose([
            T.Resize((440, 440)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        raise ValueError(f"unknown backbone {name!r}; expected one of {BACKBONES}")
    return model.eval(), transform


@torch.no_grad()
def extract_features(dataset: Dataset, backbone: str, device: str = "cuda", batch_size: int = 16) -> np.ndarray:
    model, transform = load_backbone(backbone)
    model.to(device)
    feats = []
    for start in tqdm(range(0, len(dataset), batch_size), desc=f"{backbone} features"):
        batch = torch.stack([
            transform(Image.open(dataset.root / f).convert("RGB"))
            for f in dataset.files[start:start + batch_size]
        ])
        with torch.autocast(device_type=torch.device(device).type):
            feats.append(model(batch.to(device)).float().cpu().numpy())
    return np.concatenate(feats)


def save_features(path: Path, dataset: Dataset, features: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=features, files=np.array(dataset.files))


def load_features(path: Path, dataset: Dataset) -> np.ndarray:
    """Load features saved by :func:`save_features` for the images of ``dataset``, in its order.

    The saved file may hold more images than ``dataset`` (features are extracted for every image, and
    ``load_dataset`` can leave some out), but must hold all of them.
    """
    saved = np.load(path)
    row = {f: i for i, f in enumerate(saved["files"].tolist())}
    missing = [f for f in dataset.files if f not in row]
    if missing:
        raise ValueError(f"{path} lacks {len(missing)} images of the dataset (e.g. {missing[0]}); "
                         "re-run extract_features")
    return saved["features"][[row[f] for f in dataset.files]]
