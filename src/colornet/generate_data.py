"""Synthetic dataset: one dominant coloured shape per image, with nuisance variation.

Writes data/<split>/<class>/*.png, data/metadata.csv (every sampled factor) and
data/masks_<split>.npz (foreground masks, used only for analysis).
"""
import colorsys, csv, hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from .config import *

SHAPES = ["circle", "ellipse", "square", "rectangle", "triangle", "pentagon", "star", "ring"]
SS = 3  # supersampling factor for anti-aliased edges


def sample_hsv(rng, cls):
    (h0, h1), s, v = HSV_RANGES[cls]
    return rng.uniform(h0, h1) % 360, rng.uniform(*s), rng.uniform(*v)


def hsv_rgb(h, s, v):
    return np.array(colorsys.hsv_to_rgb(h / 360, s, v))


def shape_mask(rng, shape, cx, cy, r):
    """Anti-aliased coverage mask in [0, 1]."""
    im = Image.new("L", (IMG * SS, IMG * SS), 0)
    d = ImageDraw.Draw(im)
    rot = rng.uniform(0, 2 * np.pi)
    aspect = rng.uniform(0.55, 0.8) if shape in ("ellipse", "rectangle") else 1.0

    def poly(angles, radii):
        x, y = radii * np.cos(angles), radii * np.sin(angles) * aspect
        px = cx + x * np.cos(rot) - y * np.sin(rot)
        py = cy + x * np.sin(rot) + y * np.cos(rot)
        d.polygon([(a * SS, b * SS) for a, b in zip(px, py)], fill=255)

    def regular(n):
        a = np.arange(n) * 2 * np.pi / n
        return a, np.full(n, float(r))

    if shape in ("circle", "ellipse", "ring"):
        poly(*regular(72))
        if shape == "ring":
            q = r * 0.4
            d.ellipse([(cx - q) * SS, (cy - q) * SS, (cx + q) * SS, (cy + q) * SS], fill=0)
    elif shape in ("square", "rectangle"):
        poly(np.arange(4) * np.pi / 2 + np.pi / 4, np.full(4, r * 1.1))
    elif shape == "triangle":
        poly(*regular(3))
    elif shape == "pentagon":
        poly(*regular(5))
    elif shape == "star":
        a = np.arange(10) * np.pi / 5
        poly(a, np.where(np.arange(10) % 2, r * 0.5, r * 1.1))
    return np.asarray(im.resize((IMG, IMG), Image.BOX), dtype=np.float64) / 255


def render(rng, cls):
    h, s, v = sample_hsv(rng, cls)
    # Background: low-saturation colour, kept at a minimum lightness contrast from black/white objects.
    while True:
        bh, bs, bv = rng.uniform(0, 360), rng.uniform(0, 0.30), rng.uniform(0.15, 0.95)
        if cls not in ("black", "white") or abs(bv - v) >= 0.20:
            break
    coarse = Image.fromarray(rng.normal(0, 1, (8, 8)).astype(np.float32))
    texture = np.asarray(coarse.resize((IMG, IMG), Image.BICUBIC)) * rng.uniform(0, 0.06)
    img = hsv_rgb(bh, bs, bv)[None, None] + texture[..., None]

    # Optional small distractor in another class colour, drawn beneath the target.
    distractor = ""
    if rng.random() < P_DISTRACTOR:
        distractor = str(rng.choice([c for c in CLASSES if c != cls]))
        a = rng.uniform(0, 2 * np.pi)
        m = shape_mask(rng, str(rng.choice(["circle", "square", "triangle"])),
                       32 + 23 * np.cos(a), 32 + 23 * np.sin(a), rng.uniform(5, 8))[..., None]
        img = img * (1 - m) + hsv_rgb(*sample_hsv(rng, distractor)) * m

    shape, r = str(rng.choice(SHAPES)), rng.uniform(13, 22)
    cx, cy = rng.uniform(24, 40, 2)
    mask = shape_mask(rng, shape, cx, cy, r)
    img = img * (1 - mask[..., None]) + hsv_rgb(h, s, v) * mask[..., None]

    # Acquisition effects: illumination ramp, colour cast, blur, sensor noise.
    g0, g1 = rng.uniform(*ILLUM, 2)
    th = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:IMG, 0:IMG] / (IMG - 1) - 0.5
    t = np.clip((xx * np.cos(th) + yy * np.sin(th)) / np.sqrt(2) + 0.5, 0, 1)
    cast = rng.uniform(1 - CAST, 1 + CAST, 3)
    img = np.clip(img * (g0 + (g1 - g0) * t)[..., None] * cast, 0, 1)
    pil = Image.fromarray((img * 255).round().astype(np.uint8))
    pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(*BLUR)))
    sigma = rng.uniform(*NOISE)
    img = np.asarray(pil) / 255 + rng.normal(0, sigma, (IMG, IMG, 3))
    img = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    meta = dict(hue=round(h, 2), sat=round(s, 4), val=round(v, 4), shape=shape, radius=round(r, 2),
                distractor=distractor, bg_value=round(bv, 3), bg_sat=round(bs, 3),
                gain_min=round(min(g0, g1), 3), noise=round(sigma, 4))
    return img, mask > 0.5, meta


def main():
    rows, digests = [], set()
    for split, n in SPLITS.items():
        rng = np.random.default_rng(DATA_SEED[split])
        masks = []
        for cls in CLASSES:
            out = DATA / split / cls
            out.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                img, mask, meta = render(rng, cls)
                dg = hashlib.sha256(img.tobytes()).hexdigest()
                assert dg not in digests, "duplicate image across dataset"
                digests.add(dg)
                name = f"{split}/{cls}/{cls}_{i:04d}.png"
                Image.fromarray(img).save(DATA / name)
                masks.append(mask)
                rows.append(dict(file=name, split=split, label=cls, **meta))
        np.savez_compressed(DATA / f"masks_{split}.npz", masks=np.packbits(np.array(masks), axis=-1))
    with open(DATA / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} unique images to {DATA}")


if __name__ == "__main__":
    main()
