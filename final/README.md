# Final - End-to-end LEGO inventory

Takes one photo of LEGO bricks and returns a list of which bricks are in it, how many of each, and their colors.

```
photo ──► P1 detector ──► P3 crop ──► P2 classifier ──► P3 color match ──► inventory table
          (YOLOv8n)       (224x224)   (ResNet-50, run B)  (nearest LEGO color)  + labelled photo
```

| Step | Code | Checkpoint |
|---|---|---|
| Find every brick (box per brick) | `P1/detector.py` | `detector_yolov8n_1280.pt` |
| Cut each box out, resize to 224 x 224 | `P3/crop_and_color.py` | - |
| Name the part (one of 50) | `P2/classifier.py` | `classifier_B_mix.pt` |
| Match the color | `P3/crop_and_color.py` | - |
| Count into an inventory, draw the boxes | `final/pipeline.py` | - |

Two thresholds, both chosen on dev data only:
- **Detector confidence 0.40**: best F1 on the P1 dev photos.
- **Part confidence 0.80**: where P2 dev accuracy reaches 95%. Below it the part is reported as `unknown` instead of guessed.

## Reproducing the results

**End-to-end (no training needed).** [Open `final/end_to_end.ipynb` in Colab](https://colab.research.google.com/github/divijsinghkohli/cs539-backprop-boys/blob/main/final/end_to_end.ipynb) and choose Runtime → Run all. A CPU runtime is fine and takes about a minute.
It clones this repo and downloads both checkpoints from the [`weights-v1` release](https://github.com/divijsinghkohli/cs539-backprop-boys/releases/tag/weights-v1), so no Google Drive access is needed.
It writes the files listed in `final/results/` and should match them.

**Retraining the models** (optional, needs a Colab GPU and Google Drive):

| Model | Notebooks, run in order | Time |
|---|---|---|
| Detector | `P1/notebooks/01_build_dataset.ipynb`, `P1/notebooks/02_train.ipynb` | ~1 h on a T4 |
| Classifier | `P2/notebooks/01_build_subset.ipynb`, `P2/notebooks/02_train.ipynb`, `P2/notebooks/03_evaluate.ipynb` | see `P2/` |

Both download their dataset from mostwiedzy.pl, save checkpoints to Drive, and fix the random seed (539) for the splits.

## Using it in code

```python
import pipeline

models = pipeline.load_models("detector_yolov8n_1280.pt", "classifier_B_mix.pt", device="cpu")
img, bricks = pipeline.find_bricks("photo.jpg", models)   # one row per brick
pipeline.inventory(bricks)                                # part, name, color, count
pipeline.draw_inventory(img, bricks).save("labelled.jpg")
```

## Results

Each stage on its own held-out test set:

| Stage | Test set | Result |
|---|---|---|
| Detector | 439 real photos, 1,037 bricks | mAP@0.5 **0.969**, recall 0.949, precision 0.934, count accuracy 0.841 |
| Classifier (run B) | 1,569 real photos of single bricks | top-1 **89.2%**, top-3 97.5%; 96.6% correct on the 82% of photos above the 0.80 cutoff |

Full system on the example photos (`final/results/`):

| Check | Photos | Result |
|---|---|---|
| Bricks found vs. hand-labelled boxes | 10 held-out detector test photos, 65 bricks | recall 0.969, precision 0.913, exact count on 7 of 10 photos |
| Color vs. hand-labelled colors | 2 online photos (`P3/examples/`), 11 bricks | 7 bricks found, 3 colors exactly right |
| Parts named (confidence >= 0.80) | all 12 photos, 84 boxes | 39 named, 45 unknown |

The 10 test photos were drawn at random (seed 539) from the detector's test split: 4 with one brick, 4 with 3-4 bricks and 2 with 15 and 32 bricks.
Recall and precision on them are close to the full test set (0.949 and 0.934), so plugging the stages together did not break the detector. Count accuracy is lower (7 of 10 vs. 0.841) because this sample has more busy photos than the test set.

**What we could not measure.** No public dataset has multi-brick photos labelled with part numbers: the detector photos only have boxes, and the classifier photos show one brick each.
So the share of photos whose whole inventory is exactly right could not be scored. That would need our own labelled photos.

**Where it goes wrong:**
- **Parts outside the 50 classes.** The classifier can only answer with one of its 50 parts. A brick it was never trained on is sometimes given the closest-looking part with high confidence. Part 2419 (a wedge plate) is labelled 3795 (2x6 plate), for example. Most of the 45 `unknown` bricks are probably parts outside the 50.
- **Color under real lighting.** The color matcher compares to fixed reference colors, so shadows and warm light shift its answer to a darker or nearby shade: red becomes Dark Red, blue becomes Medium Blue.
- **Built models and large bricks.** In `LEGO-02.jpg` (a built wall) and `Old_duplo_bricks.jpg` (DUPLO), touching bricks merge into one box or are missed. The detector was trained on loose bricks.
- **Non-LEGO objects.** Round magnets and buttons next to bricks are sometimes boxed (see the P1 README).

Best results come from bricks lying flat and apart on a plain background, which is the setup the proposal planned as the fallback.

## Files

```
final/
├── pipeline.py          detect -> crop -> classify -> color -> inventory, and drawing
├── end_to_end.ipynb     the notebook to run (downloads the checkpoints itself)
├── examples/
│   ├── photos/          10 held-out detector test photos (resized to 1280 px)
│   └── true_boxes.csv   their hand-labelled boxes
└── results/             output of end_to_end.ipynb
```
