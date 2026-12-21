"""Load everything the experiments need for one dataset and backbone."""

from dataclasses import dataclass

import numpy as np
import torch

from spotted.config import Config
from spotted.data import Dataset, load_dataset
from spotted.features import load_features
from spotted.location import camera_distances, load_camera_positions, location_score
from spotted.similarity import cosine_similarity


@dataclass
class Inputs:
    dataset: Dataset
    features: torch.Tensor  # (N, D) frozen backbone features
    gt: np.ndarray  # (N, N) 1 for same-individual pairs
    s_loc: torch.Tensor  # (N, N) spatio-temporal feasibility
    s_backbone: torch.Tensor  # (N, N) backbone cosine similarity (the baseline)


def load_inputs(cfg: Config, dataset_name: str, backbone: str) -> Inputs:
    dc = cfg.dataset(dataset_name)
    dataset = load_dataset(dc.images, drop_multi_animal_crops=cfg.drop_multi_animal_crops)
    features = torch.from_numpy(load_features(cfg.features_path(dataset_name, backbone), dataset))
    distances = camera_distances(dataset.cameras, load_camera_positions(dc.locations))
    s_loc = torch.from_numpy(location_score(distances, dataset.timestamps)).float()
    return Inputs(
        dataset=dataset,
        features=features,
        gt=dataset.same_identity(),
        s_loc=s_loc,
        s_backbone=cosine_similarity(features),
    )
