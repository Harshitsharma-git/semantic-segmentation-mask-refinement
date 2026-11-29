"""
Model-free mask clean-up: remove tiny blobs, fill holes, smooth edges, per class.

From notebooks/03_morphological_refinement.ipynb. For each class colour: drop
connected components <= 50 px, close with a 5x5 kernel (2 iterations), open with
a 3x3 kernel; pixels left unassigned become background.

Usage:
    python src/morphological_refine.py --masks masks --out refined_masks
"""
import argparse
import os

import cv2
import numpy as np
from tqdm import tqdm

from palette import CLASS_COLORS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--masks", required=True)
    p.add_argument("--out", default="refined_masks")
    p.add_argument("--min-area", type=int, default=50)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    k_small, k_large = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)

    for fname in tqdm(sorted(os.listdir(args.masks))):
        mask = cv2.imread(os.path.join(args.masks, fname))
        if mask is None:
            continue
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        refined = np.zeros_like(mask)
        for color in CLASS_COLORS.values():
            binary = np.all(mask == color, axis=-1).astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            cleaned = np.zeros_like(binary)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] > args.min_area:
                    cleaned[labels == i] = 1
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_large, iterations=2)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k_small, iterations=1)
            refined[cleaned == 1] = color
        refined[np.all(refined == [0, 0, 0], axis=-1)] = CLASS_COLORS["background"]
        cv2.imwrite(os.path.join(args.out, fname), cv2.cvtColor(refined, cv2.COLOR_RGB2BGR))
    print("Saved to:", args.out)


if __name__ == "__main__":
    main()
