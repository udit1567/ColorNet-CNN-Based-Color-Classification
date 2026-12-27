# ColorNet: CNN-Based Color Classification

A small PyTorch CNN that classifies the color of the dominant object in synthetic images (red, blue, green,
yellow, orange, purple, black, white), a layer-by-layer analysis of what it learns, and an IEEE-style
monochrome paper generated from the measured results.

## Run

    uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
    .venv/bin/python run_all.py                  # everything
    .venv/bin/python run_all.py --from analyze   # resume: data, train, evaluate, analyze, figures, paper

Uses Apple MPS or CUDA when available, otherwise CPU. GPU kernels are not bit-deterministic, so retrained
results can differ slightly; the dataset itself is regenerated from fixed seeds.

## Layout

| Path | Contents |
|---|---|
| `src/colornet/` | Source code. All settings are in `config.py` |
| `data/` | 8,000 PNG images in `train/val/test/<class>/`, `metadata.csv` (all generative factors), object masks |
| `models/` | `colornet_seed42.pt` (primary model), four further seeds, and the untrained `init_seed*.pt` weights |
| `logs/` | Per-epoch logs and CSV histories, run summaries with software versions |
| `results/` | `metrics.json`, `test_predictions.csv`, `analysis.json`, `analysis_arrays.npz` |
| `visualizations/paper/` | Grayscale figures, including full weight mosaics for Conv2-Conv4 |
| `visualizations/color/` | Color versions of samples, Conv1 filters, and Grad-CAM |
| `visualizations/feature_maps_full/` | Every channel of every convolutional layer, one image per class |
| `paper/ColorNet_paper.pdf` | The paper |

## How the paper stays honest

`paper.py` reads every reported result from `results/` and `logs/`. Qualitative statements are guarded by `claim()`
checks: if a new run no longer supports a statement, the build stops and names it instead of printing stale prose.
