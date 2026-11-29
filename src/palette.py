"""RGB colour palette shared by all scripts (matches the lab's semantic-mask convention)."""

# Semantic classes as RGB colours
CLASS_COLORS = {
    "background": (255, 0, 0),    # red
    "chair":      (0, 255, 0),    # green
    "person":     (0, 0, 255),    # blue
    "object":     (255, 255, 0),  # yellow
    "cabinet":    (0, 255, 255),  # cyan
    "desk":       (255, 0, 255),  # magenta
}

BORDER = (0, 0, 0)  # fixed black side borders, preserved as-is

# COCO category id (Roboflow export) -> RGB colour
COCO_ID_TO_COLOR = {
    1: CLASS_COLORS["background"],
    2: BORDER,                      # "borders" category: ignored, borders are drawn at fixed width
    3: CLASS_COLORS["cabinet"],
    4: CLASS_COLORS["chair"],
    5: CLASS_COLORS["desk"],
    6: CLASS_COLORS["object"],
    7: CLASS_COLORS["person"],
}
