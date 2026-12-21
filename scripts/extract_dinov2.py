"""DINOv2 ViT-L/14 (self-supervised, never trained for re-identification) features for the out-of-distribution test.

Same images and file format as scripts/extract_features.py, saved as outputs/features/<dataset>_dinov2.npz so
spotted.pipeline.load_inputs(cfg, dataset, "dinov2") works. Feature = CLS token (timm pooled output).
"""
import numpy as np
import timm
import torch
import torchvision.transforms as T
from PIL import Image, ImageFile
from tqdm import tqdm

from spotted.config import load_config
from spotted.data import load_dataset
from spotted.features import save_features

ImageFile.LOAD_TRUNCATED_IMAGES = True
MODEL = "vit_large_patch14_dinov2.lvd142m"

cfg = load_config()
model = timm.create_model(MODEL, pretrained=True, num_classes=0).eval().cuda()
size = model.pretrained_cfg["input_size"][-1]
transform = T.Compose([T.Resize((size, size)), T.ToTensor(),
                       T.Normalize(model.pretrained_cfg["mean"], model.pretrained_cfg["std"])])
for name, dc in cfg.datasets.items():
    ds = load_dataset(dc.images)
    feats = []
    with torch.no_grad():
        for s in tqdm(range(0, len(ds), 16), desc=name):
            batch = torch.stack([transform(Image.open(ds.root / f).convert("RGB")) for f in ds.files[s:s + 16]])
            with torch.autocast("cuda"):
                feats.append(model(batch.cuda()).float().cpu().numpy())
    feats = np.concatenate(feats)
    save_features(cfg.features_path(name, "dinov2"), ds, feats)
    print(f"{name}: {feats.shape} -> {cfg.features_path(name, 'dinov2')}")
