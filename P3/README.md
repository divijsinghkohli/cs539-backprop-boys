# P3 · LEGO brick crops and color matching

Khang Lam · ECE 539 · Team G01

P3 takes a photo and one bounding box per brick. For each box it produces a 224 × 224 RGB crop for the [P2 part classifier](../P2/) and a Rebrickable color ID for the [P4 inventory](../P4/). Both outputs keep the box order, so the part and color at the same index describe the same brick.

## Run the demo

The [demo notebook](crop_and_color_demo.ipynb) shows the boxes on two photos, the pixels sampled from each crop, and the predicted color beside each hand label. The photos and all 11 boxes are [included here](examples/), so the demo runs on a CPU using just the repository files.

Open a terminal on macOS or Linux with Python 3.10 or newer. If you already have a clone, start in the repository root and skip the first two commands.

```bash
git clone https://github.com/divijsinghkohli/cs539-backprop-boys.git
cd cs539-backprop-boys
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pillow pandas matplotlib jupyterlab
python -m jupyter lab P3/crop_and_color_demo.ipynb
```

## Use your own boxes

Run this example from the repository root. Replace the photo and box coordinates with yours. Each row is `[left, top, right, bottom]` in original-image pixels, measured from the upper-left corner. Use the same image orientation used to draw the boxes. You can also pass the six-column rows from the [P1 detector](../P1/detector.py) directly.

```python
from PIL import Image
from P3.crop_and_color import crop_bricks, match_colors

with Image.open("P3/examples/LEGO-02.jpg") as photo:
    crops = crop_bricks(photo, [[347, 367, 457, 450]])

for crop, match in zip(crops, match_colors(crops)):
    print(crop.size, match.color_name, match.color_id)
# (224, 224) Dark Red 320
```

This brick is labeled Red in the [example annotations](examples/boxes.csv). Its photographed center is closer to the Dark Red swatch. The [matcher](crop_and_color.py) takes the median RGB value over the central half of each crop’s width and height, then selects the nearest palette color in CIELAB. Each match also includes `median_rgb` and `delta_e`, the distance to the chosen swatch. Smaller distances mean closer color matches.

If you know the colors in your collection, supply a Rebrickable-format CSV with `id,name,rgb` columns and six-digit hex RGB values. Import `load_palette` from `P3.crop_and_color` and pass the result as `match_colors(crops, palette=load_palette("my_colors.csv"))`.

## Check color accuracy

Download [lego_dataset_v1.zip](https://github.com/otho560/lego-detector/blob/main/dataset/lego_dataset_v1.zip), keep it zipped, and run the [evaluation script](check_color.py) from the repository root. Replace the path with your download location.

```bash
python -m P3.check_color /path/to/lego_dataset_v1.zip
```


## Start from a photo without boxes

The [pipeline script](brick_pipeline.py) runs the P1 detector, passes each P3 crop to the P2 classifier, and writes one JSON record per detection for P4. Download both checkpoints into the repository root, then run the commands below in the same environment. [Model release](https://github.com/divijsinghkohli/cs539-backprop-boys/releases/tag/weights-v1)

```bash
python -m pip install torch torchvision ultralytics
python -m P3.brick_pipeline P3/examples/LEGO-02.jpg \
  --detector detector_yolov8n_1280.pt --classifier classifier_B_mix.pt \
  --output bricks.json
```

Each record contains the original bounding box, predicted part ID, color ID and name, and detector and part confidence scores. For a counted inventory and a labeled photo, use the team’s [end-to-end notebook and results](../final/README.md).
