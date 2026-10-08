"""Preprocessing (paper, Preprocessing): crop and mask each animal, then equalise its colours.

GroundingDINO finds the animals, SAM2 segments each detected box, and the crop is
histogram-equalised and histogram-matched to a per-dataset reference image before
the mask is applied. Images with several animals produce one output per animal,
suffixed ``_HYENA1``, ``_HYENA2``, ...

Needs the ``preprocess`` extra plus GroundingDINO and SAM2, which are installed
separately (see README).
"""

from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


class GroundedSam:
    """GroundingDINO boxes for a text prompt, refined to masks with SAM2."""

    def __init__(self, dino_config: str | Path, dino_checkpoint: str | Path, target: str = "hyena",
                 box_threshold: float = 0.35, text_threshold: float = 0.25):
        from groundingdino.util.inference import Model
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.dino = Model(model_config_path=str(dino_config), model_checkpoint_path=str(dino_checkpoint))
        self.sam = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-large")
        self.classes = [f"all {target}s"]
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    def detect(self, image: np.ndarray) -> np.ndarray:
        """(K, 4) xyxy boxes, most confident first."""
        detections = self.dino.predict_with_classes(
            image=image, classes=self.classes,
            box_threshold=self.box_threshold, text_threshold=self.text_threshold,
        )
        return detections.xyxy[np.argsort(-detections.confidence)]

    def segment(self, image: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
        """The highest-scoring SAM2 mask for each box."""
        self.sam.set_image(image)
        masks = []
        for box in boxes:
            box_masks, scores, _ = self.sam.predict(box=box, multimask_output=True)
            masks.append(box_masks[np.argmax(scores)])
        return masks


def equalise(image: np.ndarray, reference: np.ndarray | None) -> np.ndarray:
    """Histogram-equalise the luminance, then match the histogram to ``reference`` if given."""
    import cv2
    from skimage import exposure

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    out = cv2.cvtColor(cv2.merge((cv2.equalizeHist(l), a, b)), cv2.COLOR_LAB2RGB)
    if reference is not None:
        out = exposure.match_histograms(out, reference, channel_axis=2).astype(np.uint8)
    return out


def _crop(array: np.ndarray, box: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = box.astype(int)
    return array[y0:y1, x0:x1]


def preprocess_dataset(src: Path, dst: Path, model: GroundedSam, reference: Path | None = None) -> None:
    """Crop, equalise and mask every ``.jpg`` under ``src`` into the same layout under ``dst``.

    Images already present in ``dst`` are skipped, so an interrupted run can resume.
    """
    ref = np.array(Image.open(reference)) if reference is not None else None
    for path in tqdm(sorted(src.glob("**/*.jpg")), desc="preprocess"):
        out = dst / path.relative_to(src)
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as img:
            exif = img.info.get("exif", b"")
            image = np.array(img.convert("RGB"))
        boxes = model.detect(image)
        masks = model.segment(image, boxes)
        for k, (box, mask) in enumerate(zip(boxes, masks), start=1):
            processed = equalise(_crop(image, box), ref) * _crop(mask, box)[:, :, None]
            target = out if len(boxes) == 1 else out.with_name(f"{out.stem}_HYENA{k}{out.suffix}")
            Image.fromarray(processed.astype(np.uint8)).save(target, exif=exif)
