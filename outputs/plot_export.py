"""Saving rules for every figure (user, 2026-12-14):
  * never overwrite a plot: every output path must be new (FileExistsError otherwise);
  * always save the plotted data (curves / raw numbers), not only the image;
  * multi-panel figures: also save every panel as its own figure, with that panel's data.

    from plot_export import savefig, write_rows
    savefig(fig, out / "name")            # out/name.png and out/name.pdf, refuses to overwrite
    write_rows(out / "name_data.csv", rows)  # list of dicts -> CSV (union of keys), refuses to overwrite
"""
import csv
from pathlib import Path


def fresh(path: Path) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: plots and their data are never overwritten, write to a new name")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def savefig(fig, stem: Path, formats=("png", "pdf"), dpi: int = 200, **kwargs) -> list[Path]:
    """Save `fig` as stem.<ext> for each format; bbox_inches="tight" unless given (None keeps the full canvas)."""
    stem = Path(stem)
    kwargs.setdefault("bbox_inches", "tight")
    paths = [fresh(stem.parent / f"{stem.name}.{ext}") for ext in formats]
    for p in paths:
        fig.savefig(p, dpi=dpi, **kwargs)
    return paths


def write_rows(path: Path, rows: list[dict]) -> Path:
    path = fresh(path)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path
