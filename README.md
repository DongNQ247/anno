# anno

`anno` is a command-line tool that uses SAM3 to draft YOLO labels: polygon masks, and boxes made from those masks. It looks for the classes listed in `datasets/data.yaml`. Your images stay on your machine, and no API key is needed.

The labels are drafts. Review and correct them before you train a model.

## Install

You need:

- Python 3.12, an NVIDIA GPU with CUDA, and [uv](https://docs.astral.sh/uv/)
- the SAM3 checkpoint file, `sam3.pt`, from [facebook/sam3](https://huggingface.co/facebook/sam3) on Hugging Face, where you have to request access first

```bash
uv tool install git+https://github.com/DongNQ247/anno.git
```

To update to the latest version, run it again with `--force`:

```bash
uv tool install --force git+https://github.com/DongNQ247/anno.git
```

## Quick start

Run these in your project folder:

```bash
export SAM3_CHECKPOINT=/path/to/sam3.pt
anno init        # then copy images to datasets/images/ and edit datasets/data.yaml
anno doctor
anno preview 5
anno mask
anno box
anno visual
anno zip
```

## Commands

| Command | What it does |
|---|---|
| `anno help` | Shows the guide. `anno`, `anno -h` and `anno --help` do the same. |
| `anno --version` | Prints the anno version. |
| `anno init` | Creates `datasets/images`, `datasets/masks`, `datasets/labels` and a sample `datasets/data.yaml`. Existing files are left alone. |
| `anno doctor` | Checks the GPU, the checkpoint, `datasets/data.yaml` and `datasets/images`. |
| `anno preview [N]` | Draws masks and boxes on the first `N` images (default `5`) and saves them in `work/preview/`. Writes no masks or labels. |
| `anno mask` | Finds the objects and writes `datasets/masks/<image-name>.txt`. Images that already have a mask file are skipped. |
| `anno box [--force]` | Writes `datasets/labels/<image-name>.txt`, using the smallest rectangle around each mask. Existing label files are kept unless you pass `--force`. Without it, the command tells you how many boxes are older than their masks. |
| `anno visual` | Writes `work/visual/index.html`, a page that shows masks and any boxes. You can switch masks, boxes and each class on or off, and filter images with or without objects. |
| `anno zip [--mask]` | Packs `images/`, `labels/` and an exact copy of `data.yaml` into `dataset.zip`. With `--mask`, `labels/` holds the polygons instead of the boxes. Images without a label file (or a mask file, with `--mask`) are left out and counted. If packing fails, the previous zip is kept. |

Shared options:

- `--threshold FLOAT` (`preview`, `mask`): the lowest score to keep, from `0.1` to `1`. The default is `0.5`.
- `--checkpoint PATH` (`doctor`, `preview`, `mask`): the path to `sam3.pt`; `~` works. Without it, `anno` reads the `SAM3_CHECKPOINT` environment variable. It does not read `.env` files.

## Files and folders

- `datasets/images/`: your images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`). Subfolders are not searched. Two images with the same base name, such as `a.jpg` and `a.png`, cause an error.
- `datasets/data.yaml`: the class names, under `names`, as a list or a mapping. SAM3 searches for each name as written. Ids must run from `0` to `n-1`. Empty names, repeated names (ignoring case), repeated keys and `<<` are refused.
- `datasets/masks/`: YOLO polygon files (`*.txt`). An image without objects gets an empty file. A detection that yields no polygon is left out and counted.
- `datasets/masks/classes.json`: the classes `anno mask` used. See [When the classes change](#when-the-classes-change).
- `datasets/labels/`: YOLO box files (`*.txt`).
- `work/cache/masks/`: one JSON file per image with the scores, boxes and polygons SAM3 found. It is reused until the image or the checkpoint changes. Box caches from the older tool, in `work/cache/datasets/`, are neither read nor deleted.
- `work/preview/`, `work/visual/index.html`, `dataset.zip`: the output of `anno preview`, `anno visual` and `anno zip`.

## Redoing labels

### With another threshold

Delete or move the `.txt` files you want to redo in `datasets/masks/`, but keep `classes.json`. Then run `anno mask --threshold NEW_VALUE`. The cache is reused, so SAM3 does not have to search those images again. Boxes do not update on their own: run `anno box --force`.

### After editing masks

Run `anno box --force`. **It replaces every box file that has a mask file, including boxes you edited by hand.** To redo only a few images, delete their files in `datasets/labels/` and run `anno box` without `--force`.

### When the classes change

`mask`, `box`, `visual` and `zip` stop if `datasets/data.yaml` no longer matches `classes.json`, and print both lists. They also stop if `datasets/masks/` or `datasets/labels/` has `.txt` files but `classes.json` is missing. `anno mask` checks again before it writes each mask.

You can restore the old `datasets/data.yaml`. To use the new classes instead, stop any `anno mask` that is still running, move `datasets/masks` and `datasets/labels` somewhere else, and run `anno mask` again.

## When the GPU runs out of memory

If an image runs out of GPU memory, `anno` frees GPU memory and tries that image once more. If it fails again, the run continues and lists it at the end under `Failed images`.

If CUDA itself stops working, the run ends right away and keeps the masks already written. Run `anno mask` again to continue from there (or `anno preview` again if you were previewing). If it stops at the same image again, move that image out of `datasets/images`.

## Results and limits

All three tests below looked for potholes only, so they say nothing about other objects. A detection counts as correct when its IoU with a labeled box is at least 0.5. Mask quality has not been measured, because the test data only has box labels.

### Test 1: 100 road images, 94 potholes

These images were not used to choose the phrases. The boxes came straight from SAM3.

| Setup | Threshold | Correct | Wrong | F1 |
|---|---:|---:|---:|---:|
| 4 phrases from `compile` in `anno-sam3`, an earlier tool | `0.4` | 66 | 99 | 0.51 |
| The single phrase `pothole` | `0.4` | 67 | 56 | 0.62 |
| 4 phrases and a Gemini judge | `0.7` (best) | 54 | 20 | 0.64 |
| The single phrase `pothole` | `0.5` (best) | 61 | 26 | 0.67 |

The two "best" thresholds were picked on the same images they were scored on, so treat those rows as a rough guide.

### Test 2: 100 new images, 108 potholes

The phrase was `pothole`, and both thresholds were chosen before the run. The boxes again came straight from SAM3.

| Threshold | Correct | Wrong | Missed | F1 |
|---|---:|---:|---:|---:|
| `0.4` | 80 | 82 | 28 | 0.59 |
| `0.5` | 72 | 41 | 36 | 0.65 |

### Test 3: boxes made from masks

We ran `anno mask` and `anno box` on the images from test 2 at threshold `0.5`. The 143 masks matched all 143 SAM3 boxes. The IoU between a box made from a mask and SAM3's own box had a median of 0.94 and a minimum of 0.79. The score was the same as in test 2: 72 correct, 41 wrong, 36 missed, F1 0.65.

### Time per image

Measured on an RTX 3050 Laptop GPU with 4 GB, using one phrase and images of about 3680 × 2760 pixels. Model loading is not included.

| Run | Median | Mean | Slowest |
|---|---:|---:|---:|
| Test 2 (boxes only) | 10 s | 11.4 s | 31 s |
| Test 3 (masks) | 5.8 s | 6.0 s | 14 s |

The machine was not in the same condition for both runs, so this does not show that masks are faster than boxes.

## Evaluation scripts

Two scripts in `tools/` compare `datasets/labels` with a ground-truth folder, `TRUTH`, that holds `data.yaml` and `labels/`. Classes are matched by name. `score.py` prints the counts and F1. `visualize.py` writes a page to `OUT` that shows correct, wrong and missed boxes.

The scripts are not part of the installed command, so clone the repo to use them:

```bash
git clone https://github.com/DongNQ247/anno.git /path/to/anno
uv run --project /path/to/anno python /path/to/anno/tools/score.py PROJECT TRUTH [--ignore NAME ...]
uv run --project /path/to/anno python /path/to/anno/tools/visualize.py PROJECT TRUTH OUT [--ignore NAME ...]
```
