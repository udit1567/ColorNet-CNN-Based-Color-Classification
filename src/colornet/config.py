"""Single source of truth for every setting used by the pipeline and quoted in the paper."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA, MODELS, LOGS = ROOT / "data", ROOT / "models", ROOT / "logs"
RESULTS, VIS, PAPER = ROOT / "results", ROOT / "visualizations", ROOT / "paper"

CLASSES = ["red", "blue", "green", "yellow", "orange", "purple", "black", "white"]

# Foreground colour ranges in HSV: hue in degrees (may be negative = wraps), S and V in [0, 1].
HSV_RANGES = {
    "red":    ((-14, 12), (0.60, 1.00), (0.45, 1.00)),
    "blue":   ((195, 250), (0.55, 1.00), (0.40, 1.00)),
    "green":  ((80, 160), (0.45, 1.00), (0.35, 1.00)),
    "yellow": ((44, 68), (0.55, 1.00), (0.75, 1.00)),
    "orange": ((16, 40), (0.70, 1.00), (0.75, 1.00)),
    "purple": ((262, 315), (0.40, 1.00), (0.35, 1.00)),
    "black":  ((0, 360), (0.00, 0.40), (0.00, 0.18)),
    "white":  ((0, 360), (0.00, 0.08), (0.88, 1.00)),
}

IMG = 64
SPLITS = {"train": 700, "val": 150, "test": 150}      # images per class
DATA_SEED = {"train": 1001, "val": 2002, "test": 3003}

# Nuisance factors
P_DISTRACTOR = 0.30
ILLUM = (0.70, 1.10)      # range of the end-point gains of the linear illumination ramp
CAST = 0.10               # per-channel gain drawn from 1 +/- CAST
NOISE = (0.0, 0.06)       # Gaussian noise standard deviation
BLUR = (0.0, 0.8)         # Gaussian blur radius in pixels

# Training. The first seed is the pre-specified primary model used for all analyses.
SEEDS = [42, 43, 44, 45, 46]
EPOCHS = 25
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
