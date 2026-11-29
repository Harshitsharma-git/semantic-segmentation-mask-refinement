# Semantic Segmentation Mask Refinement (SAM 2 · Label Studio · Roboflow)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![SAM 2](https://img.shields.io/badge/Meta-SAM%202-blueviolet)
![OpenCV](https://img.shields.io/badge/OpenCV-masks-green)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Tools and notebooks for cleaning up the ground-truth masks of an indoor semantic-segmentation dataset: prompt-based refinement with Segment Anything (SAM / SAM 2), human correction in Label Studio and Roboflow, conversion of COCO-JSON exports back into colour-coded semantic masks, rule-based fixes, and a pixel-level audit of how much every mask changed.

> Built during a **Research internship at CAIR, IIT Mandi (May–Jul 2026)**.
> The lab's images and masks are **not** included. Notebook figures that showed lab data have been removed; text outputs (counts, statistics) are kept.

---

## Table of contents
- [Overview](#overview)
- [Motivation](#motivation)
- [Features](#features)
- [Pipeline](#pipeline)
- [Repository structure](#repository-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Data](#data)
- [Results](#results)
- [Limitations and future work](#limitations-and-future-work)
- [Author](#author)
- [License](#license)

## Overview
The target dataset uses RGB-coded semantic masks for indoor office scenes with six classes:

| Class | RGB colour |
|---|---|
| background | (255, 0, 0) red |
| chair | (0, 255, 0) green |
| person | (0, 0, 255) blue |
| object | (255, 255, 0) yellow |
| cabinet | (0, 255, 255) cyan |
| desk | (255, 0, 255) magenta |

Frames also carry fixed black borders on the left and right edges (160 px each in the 1280 × 720 frames), which every tool preserves.

The original masks for one 141-frame sequence had loose boundaries, holes and mislabelled regions (notably desks bleeding upwards). This repository contains the workflow used to refine them and to measure the result.

## Motivation
Segmentation models can only be as good as their labels. Manually redrawing 141 dense masks is slow, so the goal was to combine foundation-model prompting (SAM / SAM 2), annotation tools for human correction, and simple geometric rules, and then **quantify** the correction instead of eyeballing it.

## Features
- **SAM (ViT-H) box-prompt refinement**: one bounding box per class region, SAM predicts the mask (notebook 01).
- **SAM 2.1 (Hiera B+) point + box refinement**: every connected component (≥ 200 px) of every class becomes a prompt with its box and 15 random positive points; the best-scoring mask is morphologically closed and painted back (notebook 02, `src/sam2_refine_masks.py`).
- **SAM 2 (Hiera S) whole-class refinement**: one prompt for a whole class (chair), constrained to the vicinity of the original mask, with added/removed-pixel visualisation (notebook 04).
- **Morphological clean-up** without a model: remove blobs ≤ 50 px, close (5 × 5, 2 iterations), open (3 × 3) per class (notebook 03, `src/morphological_refine.py`).
- **Label Studio preparation**: 80/20 image-mask overlays and a `tasks.json` that points Label Studio at local files (notebook 05, `src/make_label_studio_tasks.py`).
- **COCO-JSON → semantic masks**: converts a Roboflow COCO export (polygons and RLE) into RGB masks with the class palette and fixed borders (notebook 07, `src/coco_to_semantic_masks.py`).
- **Desk heuristic**: for desk components taller than 80 px, the top 30 % is relabelled as background (notebook 08, `src/fix_desk_masks.py`).
- **Before/after audit**: per-mask changed-pixel percentage, summary statistics, top-10 list and a histogram (notebook 09, `src/compare_masks.py`).

## Pipeline

```
 Original RGB masks (141 frames)          Raw frames
            │                                  │
            ├──► SAM / SAM 2 prompt refinement (box, points, whole-class)   ← exploration
            ├──► Morphological clean-up                                      ← exploration
            │                                  │
            └──► 80/20 overlays ──► Label Studio tasks.json ──► human review
                                               │
                       Roboflow annotation ──► COCO-JSON export (141 images, 5,321 annotations)
                                               │
                              COCO → RGB semantic masks (palette + fixed borders)
                                               │
                              Desk heuristic (tall desk components: top 30 % → background)
                                               │
                              Refined masks ──► pixel-level comparison with the originals
```

## Repository structure

```
semantic-segmentation-mask-refinement/
├── notebooks/
│   ├── 01_sam_vith_box_refinement.ipynb             # SAM ViT-H, one box per class
│   ├── 02_sam2_point_box_refinement.ipynb           # SAM 2.1 Hiera B+, per-component box + points
│   ├── 03_morphological_refinement.ipynb            # Model-free clean-up
│   ├── 04_sam2_whole_class_refinement_chair.ipynb   # SAM 2 Hiera S, whole-class prompt (chair)
│   ├── 05_overlays_and_label_studio_tasks.ipynb     # Overlays + Label Studio tasks.json
│   ├── 06_coco_to_semantic_stub.ipynb               # Early empty draft of the converter (kept for history)
│   ├── 07_coco_json_to_semantic_masks.ipynb         # COCO-JSON → RGB semantic masks
│   ├── 08_coco_to_masks_with_desk_fix.ipynb         # Converter + desk heuristic (final masks)
│   └── 09_old_vs_refined_mask_comparison.ipynb      # Before/after audit
├── src/
│   ├── palette.py                     # Class colours and COCO id mapping
│   ├── sam2_refine_masks.py
│   ├── morphological_refine.py
│   ├── make_label_studio_tasks.py
│   ├── coco_to_semantic_masks.py
│   ├── fix_desk_masks.py
│   └── compare_masks.py
├── figures/refinement_change_distribution.png
├── requirements.txt
├── LICENSE
└── README.md
```

The `src/` scripts are command-line versions of the notebook code with the same parameters. The numbers in this README come from the notebooks' saved outputs.

## Setup

```bash
git clone https://github.com/Harshitsharma-git/semantic-segmentation-mask-refinement.git
cd semantic-segmentation-mask-refinement
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# SAM 2 (for sam2_refine_masks.py / notebooks 02 and 04)
git clone https://github.com/facebookresearch/sam2.git && pip install -e sam2
mkdir -p checkpoints && wget -O checkpoints/sam2.1_hiera_base_plus.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt
```

A CUDA GPU is strongly recommended for SAM / SAM 2 (the notebooks ran on Google Colab).

## Usage
Run the scripts from the repository root (`src/` modules import `palette.py`, so call them as `python src/<script>.py`).

```bash
# 1. Optional automatic refinement of the original masks
python src/sam2_refine_masks.py   --images frames/ --masks masks/ --out sam2_refined/
python src/morphological_refine.py --masks masks/ --out morph_refined/

# 2. Overlays + Label Studio tasks for human review
python src/make_label_studio_tasks.py --raw frames/ --masks masks/ --out overlays
#    → import tasks.json into Label Studio (local-files storage), or annotate in Roboflow

# 3. Roboflow COCO export → semantic masks → desk fix
python src/coco_to_semantic_masks.py --coco _annotations.coco.json --images export_images/ --out semantic_masks
python src/fix_desk_masks.py --in semantic_masks --out new_semantic_masks

# 4. Audit the change
python src/compare_masks.py --old masks/ --new new_semantic_masks/
```

`--mask-pattern` (default `184_{}_7.png`) maps a frame `N.jpg` to its mask file; change it for your naming scheme.

## Data
The frames and masks belong to the lab and are **not published**; no images, masks, overlays, COCO exports or `tasks.json` files are in this repository. The tools work with any dataset that uses the same RGB palette (or an edited `src/palette.py`). Public model checkpoints: [SAM](https://github.com/facebookresearch/segment-anything) and [SAM 2](https://github.com/facebookresearch/sam2).

## Results
From the saved outputs of `09_old_vs_refined_mask_comparison.ipynb` (original masks vs final refined masks from notebook 08; 1280 × 720 = 921,600 pixels per mask):

| Metric | Value |
|---|---|
| Masks refined and compared | **141** |
| Average pixels changed | **10.00%** |
| Maximum change | **37.98%** (349,990 px) |
| Minimum change | 4.38% (40,389 px) |
| Masks with > 10% of pixels changed | 36 |
| Masks with > 20% of pixels changed | 9 |

Other figures from the notebooks: the Roboflow COCO export held 141 images and 5,321 annotations; both the COCO conversion and the desk fix processed all 141 masks.

![Distribution of annotation refinements](figures/refinement_change_distribution.png)

Most masks changed by roughly 4–12 % (boundary tightening and small corrections). The ten largest changes (18.9–38.0 %) all come from frames 130–140 of the sequence, where large regions were relabelled.

The SAM / SAM 2 notebooks were exploratory: they produced refined masks for visual review, but no quantitative comparison of SAM output against the originals was saved, so none is reported.

## Limitations and future work
- **No independent ground truth**: "percent changed" measures how much the labels were corrected, not how correct they now are. A small, carefully hand-labelled subset would allow IoU-based validation of each method.
- **Desk heuristic is rule-based** (fixed 80 px / 30 % thresholds) and may cut real desk pixels in unusual viewpoints.
- **SAM prompts** are sampled randomly (15 points per component); results can vary between runs. Negative points and per-class prompt tuning are natural next steps.
- **Future work**: train a segmentation model on original vs refined labels and report the mIoU difference; extend the audit to per-class change; video-consistent refinement with SAM 2's memory across frames.

## Author
**Harshit Sharma**, B.Tech CSE (AI & ML), Jaypee University of Information Technology (JUIT), Solan
- GitHub: [@Harshitsharma-git](https://github.com/Harshitsharma-git)
- LinkedIn: [harshit-dot-ai](https://www.linkedin.com/in/harshit-dot-ai/)

Research internship at CAIR, IIT Mandi (May–Jul 2026).

## License
Code released under the [MIT License](LICENSE). © 2026 Harshit Sharma. The lab's data is not covered by this licence and is not distributed.
