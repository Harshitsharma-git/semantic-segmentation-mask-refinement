"""
Quantify how much each refined mask differs from the original annotation.

From notebooks/09_old_vs_refined_mask_comparison.ipynb. A pixel counts as changed
when any RGB channel differs. Writes mask_comparison_stats.csv and summary.txt.

Usage:
    python src/compare_masks.py --old old_masks --new new_semantic_masks
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--csv", default="mask_comparison_stats.csv")
    args = p.parse_args()

    rows = []
    for f in tqdm(sorted(os.listdir(args.old))):
        old = cv2.imread(os.path.join(args.old, f))
        new = cv2.imread(os.path.join(args.new, f))
        if old is None or new is None:
            continue
        changed = np.any(old != new, axis=2)
        rows.append([f, int(changed.sum()), changed.size, 100 * changed.sum() / changed.size])

    df = pd.DataFrame(rows, columns=["file", "changed_pixels", "total_pixels", "percent_changed"])
    df.to_csv(args.csv, index=False)

    summary = (
        f"Total Masks: {len(df)}\n"
        f"Average Change: {df.percent_changed.mean():.2f}%\n"
        f"Maximum Change: {df.loc[df.percent_changed.idxmax(), 'file']} {df.percent_changed.max():.2f}%\n"
        f"Minimum Change: {df.loc[df.percent_changed.idxmin(), 'file']} {df.percent_changed.min():.2f}%\n"
        f"Masks with >20% modification: {(df.percent_changed > 20).sum()}\n"
        f"Masks with >10% modification: {(df.percent_changed > 10).sum()}\n"
    )
    print(summary)
    open("summary.txt", "w").write(summary)


if __name__ == "__main__":
    main()
