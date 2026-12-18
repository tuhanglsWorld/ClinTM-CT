import csv
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import pil_to_tensor, resize, to_tensor


PathLike = Union[str, Path]
SampleTransform = Callable[[Image.Image, Image.Image], Tuple[Any, Any]]


class CLINTMCTDataset(Dataset):
    """Read paired CT images and masks listed in a CSV file."""

    required_columns = {"image_path", "mask_path"}

    def __init__(
        self,
        csv_path: PathLike,
        root_dir: Optional[PathLike] = None,
        transform: Optional[SampleTransform] = None,
        image_size: Tuple[int, int] = (256, 256),
        local_patch_size: Tuple[int, int] = (64, 64),
    ) -> None:
        self.csv_path = Path(csv_path).expanduser()
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")

        self.root_dir = (
            Path(root_dir).expanduser() if root_dir is not None else self.csv_path.parent
        )
        self.transform = transform
        self.image_size = image_size
        self.local_patch_size = local_patch_size
        if min(*image_size, *local_patch_size) <= 0:
            raise ValueError("image_size and local_patch_size must be positive")
        self.samples = self._read_csv()

    def _read_csv(self) -> List[Dict[str, str]]:
        with self.csv_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = set(reader.fieldnames or [])
            missing = self.required_columns - columns
            if missing:
                names = ", ".join(sorted(missing))
                raise ValueError(f"CSV is missing required columns: {names}")

            samples = []
            for line_number, row in enumerate(reader, start=2):
                sample = {name: (row.get(name) or "").strip() for name in self.required_columns}
                empty = [name for name, value in sample.items() if not value]
                if empty:
                    names = ", ".join(sorted(empty))
                    raise ValueError(f"CSV line {line_number} has empty fields: {names}")
                samples.append(sample)

        return samples

    def _resolve_path(self, value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.root_dir / path

    def __len__(self) -> int:
        return len(self.samples)

    def case_indices(self) -> Dict[Path, List[int]]:
        cases: Dict[Path, Dict[int, int]] = {}
        mask_dirs: Dict[Path, Path] = {}
        for index, sample in enumerate(self.samples):
            image = self._resolve_path(sample["image_path"]).resolve()
            mask = self._resolve_path(sample["mask_path"]).resolve()
            number = image.stem.removeprefix("image_")
            if not image.stem.startswith("image_") or not number.isdecimal() or mask.stem != f"mask_{number}":
                raise ValueError(f"Expected a matching image_N / mask_N slice pair: {image}, {mask}")
            if mask_dirs.setdefault(image.parent, mask.parent) != mask.parent:
                raise ValueError(f"Multiple mask directories for case {image.parent}")
            slices = cases.setdefault(image.parent, {})
            z = int(number)
            if z in slices:
                raise ValueError(f"Duplicate slice {z} in {image.parent}")
            slices[z] = index

        return {case: [slices[z] for z in sorted(slices)] for case, slices in cases.items()}

    def _split_local_patches(self, image: torch.Tensor) -> torch.Tensor:
        channels, height, width = image.shape
        patch_h, patch_w = self.local_patch_size
        if patch_h > height or patch_w > width:
            raise ValueError("local_patch_size cannot exceed image_size")
        pad_h = (patch_h - height % patch_h) % patch_h
        pad_w = (patch_w - width % patch_w) % patch_w
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="reflect")

        num_h = image.shape[1] // patch_h
        num_w = image.shape[2] // patch_w
        return (
            image.unfold(1, patch_h, patch_h)
            .unfold(2, patch_w, patch_w)
            .permute(1, 2, 0, 3, 4)
            .contiguous()
            .reshape(num_h * num_w, channels, patch_h, patch_w)
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        image_path = self._resolve_path(sample["image_path"])
        mask_path = self._resolve_path(sample["mask_path"])

        if not image_path.is_file():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Mask file not found: {mask_path}")

        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        with Image.open(mask_path) as mask_file:
            mask = mask_file.convert("L")

        if image.size != mask.size:
            raise ValueError(
                f"Image and mask sizes differ: {image_path}={image.size}, "
                f"{mask_path}={mask.size}"
            )

        image = resize(
            image,
            self.image_size,
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        mask = resize(mask, self.image_size, interpolation=InterpolationMode.NEAREST)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        if isinstance(image, Image.Image):
            image = to_tensor(image)
        if isinstance(mask, Image.Image):
            mask = pil_to_tensor(mask).gt(0).to(torch.float32)

        if not isinstance(image, torch.Tensor) or not isinstance(mask, torch.Tensor):
            raise TypeError("transform must return PIL images or torch tensors")
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if image.shape != (3, *self.image_size) or mask.shape != (1, *self.image_size):
            raise ValueError(
                "transform must preserve image shape (3, H, W) and mask shape (1, H, W)"
            )

        mask = mask.gt(0).to(image.dtype)
        local_images = self._split_local_patches(image)

        return {
            "image": image,
            "mask": mask,
            "local_images": local_images,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        }
