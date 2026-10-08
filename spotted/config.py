"""Load the dataset configuration (configs/datasets.yaml)."""

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "datasets.yaml"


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
    return Config(output_root=output_root, datasets=datasets)
