"""Join P1 boxes, P2 part IDs and P3 color IDs for Jay's inventory."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps
from P1 import detector
from P2 import classifier
from P3.crop_and_color import crop_bricks, load_palette, match_colors


def label_photo(image, detector_model, shape_model, classes, device="cpu", palette=None):
    """Return the oriented RGB photo and one P4 record per detector row."""
    photo = ImageOps.exif_transpose(image).convert("RGB")
    boxes = detector.detect(detector_model, photo, conf=0.40, device=device)
    crops = crop_bricks(photo, boxes)
    if not crops:
        return photo, []

    colors = match_colors(crops, palette)
    parts, scores, _ = classifier.predict(shape_model, crops, classes, device=device)

    records = []
    for box, part, score, color in zip(boxes, parts, scores, colors, strict=True):
        records.append({
            "bounding_box": box[:4].tolist(),
            "part_id": str(part),
            "color_id": int(color.color_id),
            "color_name": color.color_name,
            "detector_confidence": float(box[4]),
            "part_confidence": float(score),
        })
    return photo, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--palette", type=Path, help="Optional Rebrickable CSV")
    parser.add_argument("--output", type=Path, help="Write records as JSON for P4")
    args = parser.parse_args()

    for path in (args.photo, args.detector, args.classifier):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")

    root = Path(__file__).resolve().parents[1]
    classes = classifier.load_classes(root / "P2" / "classes_50.csv")
    yolo = detector.load_model(args.detector)
    resnet = classifier.load_model(args.classifier, args.device)
    palette = load_palette(args.palette) if args.palette else None

    with Image.open(args.photo) as image:
        _, records = label_photo(image, yolo, resnet, classes, args.device, palette)

    payload = json.dumps(records, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()