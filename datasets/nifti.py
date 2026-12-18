import csv
import json
import re
import warnings
from pathlib import Path

import numpy as np
from PIL import Image


PATH_COLUMNS = ("image_path", "mask_path")


def _natural_key(value: object) -> list[object]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(value))
    ]


def _nifti_stem(path: Path) -> str:
    name = path.name
    if name.lower().endswith(".nii.gz"):
        return name[:-7]
    if name.lower().endswith(".nii"):
        return name[:-4]
    raise ValueError(f"Expected a .nii or .nii.gz file: {path}")


def _case_key(path: Path, root: Path, role: str) -> str:
    stem = _nifti_stem(path)
    if stem == role:
        relative = path.relative_to(root).parent
    elif stem.startswith(f"{role}_"):
        relative = path.relative_to(root).parent / stem[len(role) + 1 :]
    else:
        relative = path.relative_to(root).parent / stem
    return "case" if relative == Path(".") else relative.as_posix()


def _volume_index(root: Path, role: str) -> dict[str, Path]:
    paths = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file()
            and (
                path.name.lower().endswith(".nii")
                or path.name.lower().endswith(".nii.gz")
            )
        ),
        key=_natural_key,
    )
    index = {}
    for path in paths:
        key = _case_key(path, root, role)
        if key in index:
            raise ValueError(f"Duplicate {role} volume for case '{key}'")
        index[key] = path
    return index


def pair_nifti_volumes(
    image_root: Path,
    mask_root: Path,
) -> list[tuple[str, Path, Path]]:
    image_root = image_root.expanduser().resolve()
    mask_root = mask_root.expanduser().resolve()
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image root not found: {image_root}")
    if not mask_root.is_dir():
        raise FileNotFoundError(f"Mask root not found: {mask_root}")

    images = _volume_index(image_root, "image")
    masks = _volume_index(mask_root, "mask")
    if not images:
        raise ValueError(f"No .nii or .nii.gz files found in {image_root}")
    missing_masks = sorted(images.keys() - masks.keys(), key=_natural_key)
    extra_masks = sorted(masks.keys() - images.keys(), key=_natural_key)
    if missing_masks or extra_masks:
        raise ValueError(
            "NIfTI image-mask mismatch: "
            f"missing masks={missing_masks[:5]}, extra masks={extra_masks[:5]}"
        )
    return [(key, images[key], masks[key]) for key in sorted(images, key=_natural_key)]


def _load_pair(image_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    try:
        import nibabel as nib
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "Reading .nii.gz files requires nibabel: pip install nibabel"
        ) from error

    native = nib.load(str(image_path))
    unit = native.header.get_xyzt_units()[0]
    if unit == "unknown":
        warnings.warn(f"{image_path}: NIfTI spatial unit unspecified, assuming mm")
    scale = {"unknown": 1.0, "mm": 1.0, "meter": 1000.0, "micron": 0.001}[unit]
    affine_mm = native.affine.copy()
    affine_mm[:3] *= scale
    geometry = {"shape": native.shape[:3], "affine_mm": affine_mm.tolist()}
    image_nii = nib.as_closest_canonical(native)
    mask_nii = nib.as_closest_canonical(nib.load(str(mask_path)))
    image = np.asarray(image_nii.dataobj, dtype=np.float32)
    mask = np.asarray(mask_nii.dataobj)
    if image.ndim > 3 and all(size == 1 for size in image.shape[3:]):
        image = image.reshape(image.shape[:3])
    if mask.ndim > 3 and all(size == 1 for size in mask.shape[3:]):
        mask = mask.reshape(mask.shape[:3])
    if image.ndim != 3 or mask.ndim != 3:
        raise ValueError(
            f"Expected 3D NIfTI volumes: image={image.shape}, mask={mask.shape}"
        )
    if image.shape != mask.shape:
        raise ValueError(
            f"NIfTI shape mismatch: image={image.shape}, mask={mask.shape}"
        )
    if not np.allclose(image_nii.affine, mask_nii.affine, atol=1e-4):
        raise ValueError(f"NIfTI affine mismatch: {image_path} and {mask_path}")
    return image, mask, geometry


def load_geometry(case_dir: Path):
    import nibabel as nib

    path = case_dir / "geometry.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Re-export all slices from the original NIfTI.")
    geometry = json.loads(path.read_text(encoding="utf-8"))
    affine = np.asarray(geometry["affine_mm"], dtype=float)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError(f"Invalid CT affine in {path}")
    spacing = nib.affines.voxel_sizes(affine)
    if np.any(spacing <= 0):
        raise ValueError(f"Invalid CT spacing in {path}")
    axes = affine[:3, :3] / spacing
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4):
        raise ValueError(f"MedPy requires orthogonal voxel axes, found shear in {path}")
    native = nib.orientations.io_orientation(affine)
    ras = nib.orientations.axcodes2ornt(("R", "A", "S"))
    to_native = nib.orientations.ornt_transform(ras, native)
    return tuple(geometry["shape"]), tuple(spacing), to_native


def _export_case(
    case_key: str,
    image_path: Path,
    mask_path: Path,
    slice_root: Path,
    window_center: float,
    window_width: float,
) -> list[dict[str, str]]:
    if window_width <= 0:
        raise ValueError("window_width must be positive")
    image, mask, geometry = _load_pair(image_path, mask_path)
    lower = window_center - window_width / 2.0
    image_dir = slice_root / "images" / case_key
    mask_dir = slice_root / "masks" / case_key
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    metadata = image_dir / "geometry.json"
    metadata.unlink(missing_ok=True)
    for path in image_dir.glob("image_*.png"):
        path.unlink()
    for path in mask_dir.glob("mask_*.png"):
        path.unlink()

    samples = []
    for slice_index in range(image.shape[2]):
        mask_slice = mask[:, :, slice_index] > 0

        image_slice = np.nan_to_num(image[:, :, slice_index], nan=lower)
        image_slice = np.clip((image_slice - lower) / window_width, 0.0, 1.0)
        image_slice = np.rint(image_slice * 255.0).astype(np.uint8)
        mask_slice = mask_slice.astype(np.uint8) * 255

        image_output = image_dir / f"image_{slice_index:04d}.png"
        mask_output = mask_dir / f"mask_{slice_index:04d}.png"
        Image.fromarray(image_slice).save(image_output)
        Image.fromarray(mask_slice).save(mask_output)
        samples.append(
            {
                "image_path": str(image_output.resolve()),
                "mask_path": str(mask_output.resolve()),
            }
        )
    metadata.write_text(json.dumps(geometry), encoding="utf-8")
    return samples


def export_cases(
    case_pairs: list[tuple[str, Path, Path]],
    slice_root: Path,
    window_center: float,
    window_width: float,
) -> list[list[dict[str, str]]]:
    cases = [
        _export_case(
            case_key,
            image_path,
            mask_path,
            slice_root,
            window_center,
            window_width,
        )
        for case_key, image_path, mask_path in case_pairs
    ]
    return [case for case in cases if case]


def write_slice_csv(path: Path, cases: list[list[dict[str, str]]]) -> int:
    rows = [sample for case in cases for sample in case]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PATH_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
