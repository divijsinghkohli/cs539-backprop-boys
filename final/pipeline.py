import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parent.parent
for folder in ("P1", "P2", "P3"):
    if str(REPO / folder) not in sys.path:
        sys.path.insert(0, str(REPO / folder))

import classifier
import crop_and_color
import detector

# Both thresholds were picked on dev sets, never on test:
#   BOX_CONF  - detector threshold with the best F1 on the P1 dev photos
#   PART_CONF - classifier confidence where P2 dev accuracy reaches 95%; below it the part is "unknown"
BOX_CONF = 0.40
PART_CONF = 0.80
UNKNOWN = "unknown"

BRICK_COLUMNS = ["x1", "y1", "x2", "y2", "box_conf", "part_id", "part_name", "part_conf",
                 "best_guess", "color", "color_id"]


def load_models(detector_weights, classifier_weights, device="cpu"):
    classes = classifier.load_classes(REPO / "P2" / "classes_50.csv")
    return {
        "detector": detector.load_model(detector_weights),
        "classifier": classifier.load_model(classifier_weights, device),
        "classes": classes,
        "names": dict(zip(classes["part_id_current"], classes["name"])),
        "device": device,
    }


def open_photo(path):
    # Phone photos are often stored sideways with a rotation tag. Apply it once here so the detector,
    # the crops and the drawn boxes all use the same upright image.
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def find_bricks(photo, models, box_conf=BOX_CONF, part_conf=PART_CONF):
    # photo: a file path or a PIL image. Returns (image, table with one row per brick).
    img = open_photo(photo) if not isinstance(photo, Image.Image) else photo.convert("RGB")

    boxes = detector.detect(models["detector"], img, conf=box_conf, device=models["device"])
    crops = crop_and_color.crop_bricks(img, boxes)
    part_ids, part_confs, _ = classifier.predict(models["classifier"], crops, models["classes"],
                                                 models["device"])
    colors = crop_and_color.match_colors(crops)

    rows = []
    for box, guess, conf, color in zip(boxes, part_ids, part_confs, colors):
        known = conf >= part_conf
        rows.append({
            "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]),
            "box_conf": float(box[4]),
            "part_id": guess if known else UNKNOWN,
            "part_name": models["names"][guess] if known else "",
            "part_conf": float(conf),
            "best_guess": guess,
            "color": color.color_name,
            "color_id": color.color_id,
        })
    return img, pd.DataFrame(rows, columns=BRICK_COLUMNS)


def inventory(bricks):
    # One row per (part, color) with how many were found, most common first and unknown parts last
    columns = ["part_id", "part_name", "color", "count"]
    if bricks.empty:
        return pd.DataFrame(columns=columns)
    table = bricks.groupby(["part_id", "part_name", "color"]).size().reset_index(name="count")
    table["is_unknown"] = table["part_id"] == UNKNOWN
    table = table.sort_values(["is_unknown", "count", "part_id"], ascending=[True, False, True])
    return table[columns].reset_index(drop=True)


def draw_inventory(img, bricks):
    # Each box is drawn in the brick's matched color, labelled with its part number
    img = img.copy()
    draw = ImageDraw.Draw(img)
    line = max(2, round(max(img.size) / 300))
    font = ImageFont.load_default(size=max(14, round(max(img.size) / 45)))
    palette = {cid: "#" + hex_code for cid, (_, hex_code) in crop_and_color.DEFAULT_PALETTE.items()}

    for b in bricks.itertuples():
        outline = palette.get(b.color_id, "#ff00ff")
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=outline, width=line)
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline="black", width=1)  # keeps white/yellow boxes visible
        label = b.part_id if b.part_id != UNKNOWN else "?"
        text_box = draw.textbbox((b.x1, b.y1), label, font=font)
        top = max(0, b.y1 - (text_box[3] - text_box[1]) - 2 * line)
        draw.rectangle([b.x1, top, text_box[2] + 2 * line, b.y1], fill="black")
        draw.text((b.x1 + line, top), label, fill="white", font=font)
    return img


def count_check(bricks, true_boxes, iou_thr=0.5):
    # Compares the detector's boxes with hand-labelled ones for one photo
    dets = bricks[["x1", "y1", "x2", "y2", "box_conf"]].to_numpy(dtype=float)
    dets = np.concatenate([dets, np.zeros((len(dets), 1))], axis=1)
    _, hit = detector.match(dets, np.asarray(true_boxes, dtype=float).reshape(-1, 4), iou_thr)
    return {"true_bricks": len(true_boxes), "found": len(bricks), "correct_boxes": int(hit.sum()),
            "count_right": len(bricks) == len(true_boxes)}
