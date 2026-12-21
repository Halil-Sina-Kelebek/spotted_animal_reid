"""Load the dataset configuration (configs/datasets.yaml, or the file named by $SPOTTED_CONFIG)."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

# $SPOTTED_CONFIG selects another dataset file for every script that calls load_config() without a path, e.g.
# SPOTTED_CONFIG=configs/my_datasets.yaml. Relative paths resolve against the repository root.
_REPO = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = _REPO / (os.environ.get("SPOTTED_CONFIG") or "configs/datasets.yaml")


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    images: Path
    locations: Path
    hotspotter: Path | None
    max_queries: int
    dbscan_eps: dict[str, dict[str, float]]  # backbone -> {"spotted": eps, "baseline": eps}


@dataclass(frozen=True)
class Config:
    output_root: Path
    datasets: dict[str, DatasetConfig]
    # Leave out crops from photos with several animals (*_HYENA<N>, identity unknown); see spotted.data.
    drop_multi_animal_crops: bool = True

    def dataset(self, name: str) -> DatasetConfig:
        if name not in self.datasets:
            raise KeyError(f"unknown dataset {name!r}; expected one of {sorted(self.datasets)}")
        return self.datasets[name]

    def features_path(self, dataset: str, backbone: str) -> Path:
        return self.output_root / "features" / f"{dataset}_{backbone}.npz"


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    data_root = Path(raw["data_root"])
    if not data_root.is_absolute():  # relative to the repository root, like output_root
        data_root = path.parent.parent / data_root
    output_root = Path(raw["output_root"])
    if not output_root.is_absolute():
        output_root = path.parent.parent / output_root

    datasets = {}
    for name, d in raw["datasets"].items():
        datasets[name] = DatasetConfig(
            name=name,
            images=data_root / d["images"],
            locations=data_root / d["locations"],
            hotspotter=Path(d["hotspotter"]) if d.get("hotspotter") else None,
            max_queries=int(d["max_queries"]),
            dbscan_eps=d["dbscan_eps"],
        )
    return Config(output_root=output_root, datasets=datasets,
                  drop_multi_animal_crops=bool(raw.get("drop_multi_animal_crops", True)))
