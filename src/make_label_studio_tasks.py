"""
Blend each raw frame with its mask (80 % image / 20 % mask) and write a Label Studio tasks.json.

From notebooks/05_overlays_and_label_studio_tasks.ipynb. Frame "N.jpg" is paired
with mask "184_N_7.png" (the lab's naming scheme; change --mask-pattern for yours).
The overlays are served to Label Studio through local-file storage.

Usage:
    python src/make_label_studio_tasks.py --raw 7 --masks 7_masks --out overlays
"""
import argparse
import json
import os

import cv2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--masks", required=True)
    p.add_argument("--out", default="overlays")
    p.add_argument("--mask-pattern", default="184_{}_7.png")
    p.add_argument("--alpha", type=float, default=0.8, help="weight of the raw image")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for fname in sorted(os.listdir(args.raw)):
        base = os.path.splitext(fname)[0]
        raw = cv2.imread(os.path.join(args.raw, fname))
        mask = cv2.imread(os.path.join(args.masks, args.mask_pattern.format(base)))
        if raw is None or mask is None:
            print("Skipping", fname)
            continue
        mask = cv2.resize(mask, (raw.shape[1], raw.shape[0]))
        overlay = cv2.addWeighted(raw, args.alpha, mask, 1 - args.alpha, 0)
        cv2.imwrite(os.path.join(args.out, fname), overlay)

    tasks = [{"data": {"image": f"/data/local-files/?d={args.out}/{f}"}}
             for f in sorted(os.listdir(args.out))]
    json.dump(tasks, open("tasks.json", "w"), indent=4)
    print(f"{len(tasks)} tasks written to tasks.json")


if __name__ == "__main__":
    main()
