import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from datasets.clintmct_dataset import CLINTMCTDataset
from models.model import CLINTMCT
from utils import SegmentationMetrics
from utils.runtime import choose_device


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    test_name: str,
) -> None:
    model.eval()
    dice_scores = []
    assd_scores = []
    progress = tqdm(loader, desc=test_name, unit="batch", dynamic_ncols=True)
    for batch in progress:
        masks = batch["mask"][:, 0]
        positive = masks.flatten(1).any(dim=1)
        if not positive.any():
            continue

        images = batch["image"][positive].to(device, non_blocking=True)
        local_images = batch["local_images"][positive].to(device, non_blocking=True)
        predictions = model(images, local_images)["pred_masks_up"][:, 0]
        for pred, target in zip((predictions >= threshold).cpu(), masks[positive]):
            metrics = SegmentationMetrics(pred, target)
            dice_scores.append(metrics.dice_coefficient())
            if metrics.pred.any():
                assd_scores.append(metrics.average_symmetric_surface_distance())
        progress.set_postfix(positive=len(dice_scores))

    dice = f"{np.mean(dice_scores):.4f}" if dice_scores else "N/A"
    assd = f"{np.mean(assd_scores):.4f}" if assd_scores else "N/A"
    print(f"[{test_name}] Dice={dice} (n={len(dice_scores)})  ASSD (px)={assd} (n={len(assd_scores)})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CLINTM-CT")
    parser.add_argument("--test", type=Path, default=Path("test.csv"), help="Test CSV file")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", help="For example: cuda, mps, or cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    image_size = int(checkpoint.get("image_size", 256))
    local_size = int(checkpoint.get("local_size", 64))
    topk = int(checkpoint.get("topk", 1))

    model = CLINTMCT(topk=topk, local_img=local_size, swin_weights=None).to(device)
    model.load_state_dict(state_dict)
    epoch = checkpoint.get("epoch", "unknown")

    print(f"device={device} checkpoint_epoch={epoch}")
    dataset = CLINTMCTDataset(
        csv_path=args.test,
        root_dir=args.data_root,
        image_size=(image_size, image_size),
        local_patch_size=(local_size, local_size),
    )
    if not dataset:
        raise ValueError(f"Dataset is empty: {args.test}")
    indices = [index for case in dataset.case_indices().values() for index in case]
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    evaluate(model, loader, device, args.threshold, args.test.stem)


if __name__ == "__main__":
    main()
