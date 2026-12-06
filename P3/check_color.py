"""Score P3 on the test split of otho560/lego-detector's lego_dataset_v1.zip."""
import argparse
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

from PIL import Image
from P3.crop_and_color import DEFAULT_PALETTE, crop_bricks, match_colors

# data.yaml order: Black, Blue, Green, Orange, Red, White, Yellow
COLOR_IDS = (0, 1, 2, 25, 4, 15, 14)


def pixel_box(values, w, h):
    if len(values) == 4:  # YOLO center x, center y, width, height
        cx, cy, bw, bh = values
        return [(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h]
    if len(values) < 6 or len(values) % 2:
        raise ValueError("Invalid polygon annotation")
    xs, ys = values[::2], values[1::2]
    return [min(xs)*w, min(ys)*h, max(xs)*w, max(ys)*h]


def evaluate(archive):
    palettes = {
        "24 colors": DEFAULT_PALETTE,
        "7 labeled colors": {i: DEFAULT_PALETTE[i] for i in COLOR_IDS},
    }
    correct = dict.fromkeys(palettes, 0)
    total = 0

    with ZipFile(archive) as z:
        images = sorted(
            p for p in z.namelist()
            if p.startswith("test/images/") and p.lower().endswith(".jpg")
        )
        for path in images:
            label = "test/labels/" + PurePosixPath(path).stem + ".txt"
            boxes, expected = [], []
            with Image.open(BytesIO(z.read(path))) as photo:
                w, h = photo.size
                for line in z.read(label).decode().splitlines():
                    if not line.strip():
                        continue
                    cls, *coords = line.split()
                    boxes.append(pixel_box(list(map(float, coords)), w, h))
                    expected.append(COLOR_IDS[int(cls)])
                crops = crop_bricks(photo, boxes)

            for name, palette in palettes.items():
                matches = match_colors(crops, palette)
                correct[name] += sum(
                    m.color_id == y for m, y in zip(matches, expected, strict=True)
                )
            total += len(expected)

    if not total:
        raise ValueError("No labeled test bricks found.")
    print(f"{len(images)} photos, {total} annotated bricks")
    for name, hits in correct.items():
        print(f"{name}: {hits}/{total} ({hits/total:.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    evaluate(parser.parse_args().archive)