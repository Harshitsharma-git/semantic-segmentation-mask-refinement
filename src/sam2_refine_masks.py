"""
Refine coarse RGB semantic masks with SAM 2 (point + box prompts per connected component).

From notebooks/02_sam2_point_box_refinement.ipynb. For every class colour except
background, each connected component (>= 200 px) becomes one prompt: its bounding
box plus 15 random positive points inside it. The highest-scoring SAM 2 mask is
closed with a 5x5 kernel and painted with the class colour. Black side borders
from the original mask are preserved.

Requires the SAM 2 repo (pip install -e . in a clone of facebookresearch/sam2)
and a checkpoint, e.g. checkpoints/sam2.1_hiera_base_plus.pt.

Usage:
    python src/sam2_refine_masks.py --images 7 --masks 7_masks --out refined_masks
"""
import argparse
import os

import cv2
import numpy as np
import torch
from scipy import ndimage
from tqdm import tqdm
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from palette import CLASS_COLORS


def component_boxes(binary, min_pixels=200):
    labels, num = ndimage.label(binary)
    boxes = []
    for i in range(1, num + 1):
        ys, xs = np.where(labels == i)
        if len(xs) < min_pixels:
            continue
        boxes.append((i, [xs.min(), ys.min(), xs.max(), ys.max()]))
    return labels, boxes


def sample_points(binary, n=15):
    ys, xs = np.where(binary)
    if len(xs) == 0:
        return None
    idx = np.random.choice(len(xs), min(n, len(xs)), replace=False)
    return np.stack([xs[idx], ys[idx]], axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--masks", required=True)
    p.add_argument("--out", default="refined_masks")
    p.add_argument("--mask-pattern", default="184_{}_7.png")
    p.add_argument("--checkpoint", default="checkpoints/sam2.1_hiera_base_plus.pt")
    p.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = SAM2ImagePredictor(build_sam2(args.config, args.checkpoint, device=device))
    kernel = np.ones((5, 5), np.uint8)

    for fname in tqdm(sorted(os.listdir(args.images))):
        base = os.path.splitext(fname)[0]
        mask_path = os.path.join(args.masks, args.mask_pattern.format(base))
        if not os.path.exists(mask_path):
            continue
        image = cv2.cvtColor(cv2.imread(os.path.join(args.images, fname)), cv2.COLOR_BGR2RGB)
        mask = cv2.cvtColor(cv2.imread(mask_path), cv2.COLOR_BGR2RGB)
        predictor.set_image(image)

        refined = np.zeros_like(mask)
        refined[:] = CLASS_COLORS["background"]
        refined[np.all(mask == [0, 0, 0], axis=-1)] = [0, 0, 0]   # keep borders

        for cls, color in CLASS_COLORS.items():
            if cls == "background":
                continue
            labels, boxes = component_boxes(np.all(mask == color, axis=-1))
            for comp_id, box in boxes:
                points = sample_points(labels == comp_id)
                if points is None:
                    continue
                masks_pred, scores, _ = predictor.predict(
                    point_coords=points,
                    point_labels=np.ones(len(points), dtype=np.int32),
                    box=np.array(box),
                    multimask_output=True,
                )
                pred = masks_pred[np.argmax(scores)].astype(np.uint8)
                pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, kernel).astype(bool)
                refined[pred] = color

        cv2.imwrite(os.path.join(args.out, base + ".png"), cv2.cvtColor(refined, cv2.COLOR_RGB2BGR))
    print("Done:", args.out)


if __name__ == "__main__":
    main()
