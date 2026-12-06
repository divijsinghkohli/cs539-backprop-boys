# LEGO Piece Recognition & Inventory

ECE 539, Fall 2026, Team G01 (backprop boys)

Takes a photo of loose LEGO bricks and returns a list of which bricks are in it, how many of each and their colors, plus the photo with a labelled box on every brick.

**Run it:** [open the end-to-end notebook in Colab](https://colab.research.google.com/github/divijsinghkohli/cs539-backprop-boys/blob/main/final/end_to_end.ipynb) and choose Runtime → Run all.
It needs no Google Drive or training: it downloads the trained models from the [`weights-v1` release](https://github.com/divijsinghkohli/cs539-backprop-boys/releases/tag/weights-v1) and runs on a CPU runtime in about a minute.

## How it works

```
photo ──► detector ──► crop ──► classifier ──► color match ──► inventory table
          (YOLOv8n)    224x224  (ResNet-50)    (nearest LEGO   + labelled photo
                                                 color)
```

1. A **YOLOv8n detector**, fine-tuned from COCO weights, draws a box around every brick.
2. Each box is **cropped** and resized to 224 x 224.
3. A **ResNet-50 classifier**, fine-tuned from ImageNet weights, names the part as one of the 50 most common LEGO parts.
4. Each crop's **color** is matched to the nearest standard LEGO color.
5. The bricks are **counted** by part and color.

## Results

| Stage | Held-out test set | Result |
|---|---|---|
| Detector | 439 real photos, 1,037 bricks | mAP@0.5 **0.969**, recall 0.949 |
| Classifier, run B (renders + real photos) | 1,569 real photos | top-1 **89.2%**, top-3 97.5% |
| Classifier, run A (renders only, baseline) | same | top-1 48.3% |
| Full system | 10 test photos, 65 bricks | recall 0.969, precision 0.913, exact brick count on 7 of 10 photos |

Details, failure examples and limitations: [`final/README.md`](final/README.md).

## Repository layout

| Folder | Contents | Owner |
|---|---|---|
| [`final/`](final/) | End-to-end pipeline and notebook, example photos, results | Divij Kohli |
| [`P1/`](P1/) | Brick detector: dataset builder, training notebook, test results | Divij Kohli |
| [`P2/`](P2/) | Shape classifier: data subset, training (runs A and B), evaluation | Isaiah Dietrich |
| [`P3/`](P3/) | Crop step and color matcher | Khang Lam |
| [`P4/`](P4/) | Inventory builder: count by part and color, draw boxes on the photo, demo notebook | Jay Dixit |

## Reproducing everything

| What | How | Needs |
|---|---|---|
| End-to-end results (`final/results/`) | `final/end_to_end.ipynb` | Nothing: Colab CPU, about 1 minute |
| Detector training | `P1/notebooks/01_build_dataset.ipynb`, then `02_train.ipynb` | Colab GPU and Google Drive, about 1 hour |
| Classifier training and evaluation | `P2/notebooks/01_build_subset.ipynb`, `02_train.ipynb`, `03_evaluate.ipynb` | Colab GPU and Google Drive |

Every split uses seed 539 and is 70/15/15 train/dev/test. Thresholds are picked on dev; test is only used for the final numbers.

## Data

- Detector: *Tagged images with LEGO bricks* (Boiński, 2021), [mostwiedzy.pl](https://mostwiedzy.pl/en/open-research-data/tagged-images-with-lego-bricks,202309140833448152311-0).
- Classifier: *LEGO bricks for training classification network* (Boiński, Zaraziński & Śledź, 2021), CC BY, [doi:10.34808/rcza-jy08](https://doi.org/10.34808/rcza-jy08).
- Colors: [Rebrickable color list](https://rebrickable.com/downloads/).

## References

- Boiński, T. (2021). Hierarchical 2-step neural-based LEGO bricks detection and labeling. IBIMA Conference.
- Boiński, T., Zawora, K., & Szymański, J. (2022). How to sort them? A network for LEGO bricks classification. ICCS 2022.
- Boiński, T. (2023). Photos and rendered images of LEGO bricks. Scientific Data, 10, 811.
- Boiński, T. M., Zaraziński, S., & Śledź, B. (2021). LEGO bricks for training classification network (Version 1.1) [Data set]. Gdańsk University of Technology.
