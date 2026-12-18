from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
from medpy.metric import binary
from PIL import Image


Spacing = Optional[Union[float, Tuple[float, ...]]]


class SegmentationMetrics:
    """Compute binary segmentation metrics from arrays, tensors, or image paths."""

    def __init__(self, pred_mask: object, gt_mask: object, threshold: float = 0.5):
        pred = self._load_mask(pred_mask)
        gt = self._load_mask(gt_mask)
        if pred.shape != gt.shape:
            raise ValueError(f"Mask shape mismatch: pred={pred.shape}, gt={gt.shape}")
        if pred.ndim not in (2, 3):
            raise ValueError(f"Expected a 2D or 3D mask, got shape {pred.shape}")

        self.pred = pred > threshold
        self.gt = gt > 0

    @staticmethod
    def _load_mask(mask: object) -> np.ndarray:
        if isinstance(mask, (str, Path)):
            path = Path(mask)
            if not path.is_file():
                raise FileNotFoundError(f"Mask file not found: {path}")
            with Image.open(path) as image:
                array = np.asarray(image.convert("L"))
        elif isinstance(mask, np.ndarray):
            array = mask
        elif all(hasattr(mask, name) for name in ("detach", "cpu", "numpy")):
            array = mask.detach().cpu().numpy()
        else:
            raise TypeError("Mask must be a NumPy array, PyTorch tensor, or image path")
        array = np.asarray(array)
        return array if array.ndim in (2, 3) else array.squeeze()

    def dice_coefficient(self) -> float:
        return float(binary.dc(self.pred, self.gt))

    def precision(self) -> float:
        if not self.pred.any():
            return 0.0
        return float(binary.precision(self.pred, self.gt))

    def sensitivity(self) -> float:
        return float(binary.sensitivity(self.pred, self.gt))

    @staticmethod
    def _normalize_spacing(spacing: Spacing, ndim: int) -> Tuple[float, ...]:
        if spacing is None:
            return (1.0,) * ndim
        if isinstance(spacing, (int, float)):
            spacing = (float(spacing),) * ndim
        if len(spacing) != ndim:
            raise ValueError(f"Spacing must contain {ndim} values, got {spacing}")
        spacing = tuple(float(value) for value in spacing)
        if any(value <= 0 for value in spacing):
            raise ValueError("Spacing values must be positive")
        return spacing

    def average_symmetric_surface_distance(
        self,
        spacing: Spacing = None,
        connectivity: int = 1,
    ) -> float:
        if not self.pred.any() and not self.gt.any():
            return 0.0
        if not self.pred.any() or not self.gt.any():
            return float("nan")
        if not 1 <= connectivity <= self.pred.ndim:
            raise ValueError(f"connectivity must be between 1 and {self.pred.ndim}")
        spacing = self._normalize_spacing(spacing, self.pred.ndim)
        return float(binary.assd(self.pred, self.gt, voxelspacing=spacing, connectivity=connectivity))

    def compute_all_metrics(
        self,
        spacing: Spacing = None,
        connectivity: int = 1,
    ) -> Tuple[Dict[str, Dict[str, float]], int, int]:
        metrics = {
            "DSC": self.dice_coefficient(),
            "ASSD": self.average_symmetric_surface_distance(spacing, connectivity),
            "PRE": self.precision(),
            "SEN": self.sensitivity(),
        }
        return {
            "overall": metrics,
        }, int(np.count_nonzero(self.pred)), int(np.count_nonzero(self.gt))
