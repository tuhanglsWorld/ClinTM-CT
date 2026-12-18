import argparse
from pathlib import Path

from .nifti import export_cases, pair_nifti_volumes, write_slice_csv


def extract_test_dataset(
    image_root: Path,
    mask_root: Path,
    output: Path = Path("test1.csv"),
    window_center: float = 50.0,
    window_width: float = 120.0,
) -> None:
    output = output.expanduser().resolve()
    case_pairs = pair_nifti_volumes(image_root, mask_root)
    slice_root = output.parent / f"{output.stem}_slices"
    cases = export_cases(
        case_pairs,
        slice_root,
        window_center,
        window_width,
    )

    slices = write_slice_csv(output, cases)
    print(f"{output.stem}: {len(cases)} cases, {slices} slices, csv={output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export all paired NIfTI volumes as one test CSV"
    )
    parser.add_argument("image_root", type=Path)
    parser.add_argument("mask_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("test1.csv"))
    parser.add_argument("--window-center", type=float, default=50.0)
    parser.add_argument("--window-width", type=float, default=120.0)
    args = parser.parse_args()

    extract_test_dataset(
        image_root=args.image_root,
        mask_root=args.mask_root,
        output=args.output,
        window_center=args.window_center,
        window_width=args.window_width,
    )


if __name__ == "__main__":
    main()
