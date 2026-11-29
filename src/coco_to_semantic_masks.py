"""
Convert a Roboflow COCO-JSON export into RGB semantic masks.

From notebooks/07_coco_json_to_semantic_masks.ipynb. Each image starts as red
background; COCO polygons and RLE masks are painted with their class colour;
fixed-width black borders are drawn on the left and right edges.

Usage:
    python src/coco_to_semantic_masks.py --coco _annotations.coco.json --images dataset --out semantic_masks
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm

from palette import COCO_ID_TO_COLOR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coco", default="_annotations.coco.json")
    p.add_argument("--images", default="dataset")
    p.add_argument("--out", default="semantic_masks")
    p.add_argument("--left-border", type=int, default=160)
    p.add_argument("--right-border", type=int, default=160)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    coco = json.load(open(args.coco))
    print("Images:", len(coco["images"]), "Annotations:", len(coco["annotations"]))

    by_image = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    for info in tqdm(coco["images"]):
        if not os.path.exists(os.path.join(args.images, info["file_name"])):
            print("Missing:", info["file_name"])
            continue
        h, w = info["height"], info["width"]
        mask = np.zeros((h, w, 3), dtype=np.uint8)
        mask[:] = COCO_ID_TO_COLOR[1]

        for ann in by_image.get(info["id"], []):
            cls = ann["category_id"]
            if cls == 2 or cls not in COCO_ID_TO_COLOR:   # border class is drawn below
                continue
            color = COCO_ID_TO_COLOR[cls]
            seg = ann["segmentation"]
            if isinstance(seg, list):                    # polygons
                for poly in seg:
                    pts = np.array(poly).reshape(-1, 2).astype(np.int32)
                    cv2.fillPoly(mask, [pts], color)
            elif isinstance(seg, dict):                  # RLE
                binary = mask_utils.decode({"counts": seg["counts"], "size": seg["size"]})
                mask[binary == 1] = color

        mask[:, :args.left_border] = (0, 0, 0)
        mask[:, w - args.right_border:] = (0, 0, 0)
        name = os.path.splitext(info["file_name"])[0] + ".png"
        Image.fromarray(mask).save(os.path.join(args.out, name))

    print("Masks saved to:", args.out)


if __name__ == "__main__":
    main()
