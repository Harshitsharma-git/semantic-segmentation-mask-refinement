"""
Heuristic desk clean-up: for tall desk components, relabel the upper part as background.

From notebooks/08_coco_to_masks_with_desk_fix.ipynb (final version:
components taller than 80 px lose their top 30 %; blobs under 500 px are ignored).

Usage:
    python src/fix_desk_masks.py --in semantic_masks --out new_semantic_masks
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from palette import CLASS_COLORS

DESK = np.array(CLASS_COLORS["desk"], dtype=np.uint8)
BG = np.array(CLASS_COLORS["background"], dtype=np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="semantic_masks")
    p.add_argument("--out", default="new_semantic_masks")
    p.add_argument("--min-area", type=int, default=500)
    p.add_argument("--min-desk-height", type=int, default=80)
    p.add_argument("--remove-top-frac", type=float, default=0.30)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for fname in tqdm(sorted(os.listdir(args.inp))):
        if not fname.endswith(".png"):
            continue
        mask = np.array(Image.open(os.path.join(args.inp, fname)).convert("RGB"))
        fixed = mask.copy()
        desk = np.all(mask == DESK, axis=2).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(desk, connectivity=8)
        rows = np.arange(mask.shape[0])[:, None]
        for lab in range(1, n):
            if stats[lab, cv2.CC_STAT_AREA] < args.min_area:
                continue
            comp = labels == lab
            ys, _ = np.where(comp)
            top, bottom = ys.min(), ys.max()
            height = bottom - top
            if height < args.min_desk_height:      # normal desk strips stay unchanged
                continue
            cutoff = int(top + args.remove_top_frac * height)
            fixed[comp & (rows < cutoff)] = BG
        Image.fromarray(fixed).save(os.path.join(args.out, fname))
    print("Saved to:", args.out)


if __name__ == "__main__":
    main()
