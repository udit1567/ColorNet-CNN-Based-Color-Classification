"""All figures. visualizations/paper/*.png are strictly grayscale (mode L) and used in the PDF;
visualizations/color/*.png are colour versions for on-screen inspection."""
import csv, json
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from .analyze import gradcam
from .config import *
from .data import load
from .model import CONV_SPEC, LAYERS, load_model

COL, WIDE = 3.45, 7.1           # IEEE column and text widths (inches)
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "figure.constrained_layout.use": True})
CAP = [c.capitalize() for c in CLASSES]
STAGES = LAYERS + ["fc1"]
STAGE_LBL = ["Conv1", "Conv2", "Conv3", "Conv4", "FC1"]


def save(fig, name):
    p = VIS / "paper" / f"{name}.png"
    fig.savefig(p); plt.close(fig)
    Image.open(p).convert("L").save(p, dpi=(400, 400))


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def unit(a):
    return (a - a.min()) / (np.ptp(a) + 1e-9)


def samples(x, y):
    """One image per class with its R, G, B planes, so colour is legible in monochrome."""
    pick = [int(np.where(y == c)[0][3]) for c in range(8)]
    fig, ax = plt.subplots(4, 8, figsize=(WIDE, 3.55))
    for j, i in enumerate(pick):
        rgb = x[i].transpose(1, 2, 0)
        for r, im in enumerate([rgb @ [0.299, 0.587, 0.114], *x[i]]):
            ax[r, j].imshow(im, cmap="gray", vmin=0, vmax=1); bare(ax[r, j])
        ax[0, j].set_title(CAP[j], fontsize=8)
    for r, t in enumerate(["Luminance", "R", "G", "B"]): ax[r, 0].set_ylabel(t)
    save(fig, "samples")
    fig, ax = plt.subplots(8, 12, figsize=(9, 6.2))
    for c in range(8):
        for k in range(12):
            ax[c, k].imshow(x[np.where(y == c)[0][k]].transpose(1, 2, 0)); bare(ax[c, k])
        ax[c, 0].set_ylabel(CAP[c])
    fig.savefig(VIS / "color" / "samples.png", dpi=200); plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(WIDE, 1.05)); ax.set_xlim(-0.4, 100.4); ax.set_ylim(4, 18.6); ax.axis("off")
    boxes = [("Input", "3×64×64")]
    size = 64
    for i, (_, o, k) in enumerate(CONV_SPEC):
        boxes.append((f"Conv{i+1} {k}×{k}\nBN, ReLU", f"{o}×{size}×{size}"))
        if i < 3: size //= 2; boxes.append(("Max\npool", f"{o}×{size}×{size}"))
    boxes += [("GAP", "64"), ("FC1\nReLU", "64"), ("Drop\nout", "64"), ("FC2", "8")]
    w = [9.4 if "Conv" in b[0] else 5.6 for b in boxes]
    gap = (100 - sum(w)) / (len(w) - 1); px = 0
    for (t, s), wi in zip(boxes, w):
        conv = "Conv" in t
        ax.add_patch(Rectangle((px, 8), wi, 10, fc="0.88" if conv else "white", ec="black", lw=0.8))
        ax.text(px + wi / 2, 13, t, ha="center", va="center", fontsize=7)
        ax.text(px + wi / 2, 5.4, s, ha="center", va="center", fontsize=5.8)
        if px + wi < 99:
            ax.annotate("", (px + wi + gap, 13), (px + wi, 13),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black", shrinkA=0, shrinkB=0, mutation_scale=5))
        px += wi + gap
    save(fig, "architecture")


def curves():
    H = []
    for s in SEEDS:
        with open(LOGS / f"history_seed{s}.csv") as f:
            H.append([[float(r[k]) for k in ("train_loss", "val_loss", "train_acc", "val_acc")] for r in csv.DictReader(f)])
    H = np.array(H); ep = np.arange(1, H.shape[1] + 1)
    fig, ax = plt.subplots(2, 1, figsize=(COL, 3.7), sharex=True)
    for a, (i, j), lab, sc in ((ax[0], (0, 1), "Cross-entropy loss", 1), (ax[1], (2, 3), "Accuracy (%)", 100)):
        for k, ls, g, n in ((i, "-", "0.55", "Training"), (j, "--", "0.8", "Validation")):
            v = H[:, :, k] * sc
            a.fill_between(ep, v.min(0), v.max(0), color=g, alpha=0.5, lw=0)
            a.plot(ep, v[0], ls, color="black", label=n)
        a.set_ylabel(lab); a.legend(); a.grid(axis="y", color="0.9", lw=0.5)
    ax[0].set_yscale("log"); ax[1].set_ylim(80, 100.3); ax[1].set_xlabel("Epoch")
    save(fig, "curves")


def confusion(m):
    c = np.array(m["seeds"][str(SEEDS[0])]["confusion"])
    fig, ax = plt.subplots(figsize=(COL, 3.1))
    ax.imshow(np.sqrt(c / c.sum(1, keepdims=True)), cmap="Greys", vmin=0, vmax=1.15)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, c[i, j], ha="center", va="center", fontsize=7.5,
                    color="white" if i == j else "black" if c[i, j] else "0.6")
    ax.set_xticks(range(8), CAP, rotation=45, ha="right"); ax.set_yticks(range(8), CAP)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(True)
    save(fig, "confusion")


def filters(A):
    w = A["w1_conv1"]
    order = np.argsort(-A["chroma"])
    fig, ax = plt.subplots(8, 7, figsize=(COL, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 1, .35, 1, 1, 1]))
    for n, f in enumerate(order):
        r, off = n % 8, 4 * (n // 8); lim = abs(w[f]).max()
        for c in range(3):
            a = ax[r, off + c]; a.imshow(w[f, c], cmap="gray", vmin=-lim, vmax=lim); bare(a)
            if r == 0: a.set_title("RGB"[c], fontsize=8)
        ax[r, off].set_ylabel(f"{f+1}", rotation=0, ha="right", va="center", fontsize=7)
    for r in range(8): ax[r, 3].axis("off")
    save(fig, "conv1_filters")
    fig, ax = plt.subplots(2, 8, figsize=(8, 2.3))
    for a, f in zip(ax.flat, order):
        a.imshow(0.5 + w[f].transpose(1, 2, 0) / (2 * abs(w[f]).max())); bare(a); a.set_title(f"Filter {f+1}", fontsize=7)
    fig.savefig(VIS / "color" / "conv1_filters_rgb.png", dpi=200); plt.close(fig)
    # Complete weight mosaics for the deeper convolutions (rows = outputs, columns = inputs).
    for k in LAYERS[1:]:
        v = A[f"w1_{k}"]; o, i, h, _ = v.shape
        g = np.full((o * (h + 1), i * (h + 1)), np.nan)
        for p in range(o):
            for q in range(i): g[p * (h + 1):p * (h + 1) + h, q * (h + 1):q * (h + 1) + h] = v[p, q]
        fig, a = plt.subplots(figsize=(7, 7 * o / i + .3)); L = np.abs(v).max() * .7
        a.imshow(g, cmap="gray", vmin=-L, vmax=L); bare(a)
        a.set_xlabel("Input channel"); a.set_ylabel("Output channel"); save(fig, f"weights_{k}")


def weights(A):
    fig, ax = plt.subplots(2, 3, figsize=(COL, 2.5))
    for a, k, t in zip(ax.flat, STAGES + ["fc2"], STAGE_LBL + ["FC2"]):
        u, v = A[f"w0_{k}"].ravel(), A[f"w1_{k}"].ravel()
        lim = np.percentile(np.abs(np.r_[u, v]), 99.8); b = np.linspace(-lim, lim, 41)
        a.hist(v, b, density=True, color="0.75", label="Trained")
        a.hist(u, b, density=True, histtype="step", color="black", lw=0.8, label="Initial")
        a.set_title(t, fontsize=8); a.set_yticks([]); a.spines["left"].set_visible(False)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=2)
    save(fig, "weight_hist")


def feature_maps(net, x, y):
    """Four strongest channels per stage for three classes with similar shapes of input."""
    pick = [int(np.where(y == CLASSES.index(c))[0][3]) for c in ("red", "blue", "white")]
    fig = plt.figure(figsize=(WIDE, 1.85))
    gs = fig.add_gridspec(3, 21, width_ratios=[1] + ([.12] + [1] * 4) * 4)
    for r, i in enumerate(pick):
        c = {}
        with torch.no_grad(): net(torch.from_numpy(x[i:i + 1]), capture=c)
        a = fig.add_subplot(gs[r, 0]); a.imshow(x[i].transpose(1, 2, 0) @ [0.299, 0.587, 0.114], cmap="gray", vmin=0, vmax=1)
        bare(a); a.set_ylabel(CAP[y[i]])
        if r == 0: a.set_title("Input", fontsize=8)
        for l, k in enumerate(LAYERS):
            v = c[k][0].numpy(); top = np.argsort(-v.mean((1, 2)))[:4]
            for j, ch in enumerate(top):
                a = fig.add_subplot(gs[r, 2 + 5 * l + j]); a.imshow(unit(v[ch]), cmap="gray"); bare(a)
                a.set_xlabel(f"{ch+1}", fontsize=6, labelpad=1)
                if r == 0 and j == 0: a.set_title(STAGE_LBL[l], fontsize=8, loc="left")
    save(fig, "feature_maps")
    # Every channel of every layer for one image per class, for completeness.
    for c0 in range(8):
        i = int(np.where(y == c0)[0][3]); c = {}
        with torch.no_grad(): net(torch.from_numpy(x[i:i + 1]), capture=c)
        fig, ax = plt.subplots(11, 16, figsize=(9, 6.6)); [bare(a) for a in ax.flat]
        row = 0
        for l, k in enumerate(LAYERS):
            v = c[k][0].numpy(); ax[row, 0].set_ylabel(STAGE_LBL[l])
            for j in range(len(v)): ax[row + j // 16, j % 16].imshow(unit(v[j]), cmap="gray")
            row += len(v) // 16
        fig.savefig(VIS / "feature_maps_full" / f"{CLASSES[c0]}.png", dpi=150); plt.close(fig)


def cams(net, x, y):
    pick = [int(np.where(y == CLASSES.index(c))[0][5]) for c in ("red", "yellow", "purple", "white")]
    g = gradcam(net, torch.from_numpy(x[pick]))
    fig, ax = plt.subplots(4, 5, figsize=(COL, 2.95))
    figc, axc = plt.subplots(4, 5, figsize=(6, 5))
    for r, i in enumerate(pick):
        rgb = x[i].transpose(1, 2, 0)
        ax[r, 0].imshow(rgb @ [0.299, 0.587, 0.114], cmap="gray", vmin=0, vmax=1); axc[r, 0].imshow(rgb)
        ax[r, 0].set_ylabel(CAP[y[i]]); axc[r, 0].set_ylabel(CAP[y[i]])
        for j, k in enumerate(LAYERS):
            m = g[k][r].numpy(); m = m / (m.max() + 1e-9)
            ax[r, j + 1].imshow(m, cmap="gray", vmin=0, vmax=1)
            axc[r, j + 1].imshow(rgb * m[..., None])
    for q in (ax, axc):
        for a, t in zip(q[0], ["Input"] + STAGE_LBL): a.set_title(t, fontsize=8)
        for a in q.flat: bare(a)
    figc.savefig(VIS / "color" / "gradcam.png", dpi=200); plt.close(figc)
    save(fig, "gradcam")


def hue_tuning(A):
    fig, ax = plt.subplots(5, 1, figsize=(COL, 4.7), sharex=True)
    for a, k, t in zip(ax, STAGES, STAGE_LBL):
        v = A[f"hue_{k}"]; v = v[:, v.max(0) > 1e-3]; v = v / v.max(0)
        v = v[:, np.argsort(v.argmax(0))]
        a.imshow(v.T, aspect="auto", cmap="Greys", extent=(0, 360, v.shape[1], 0), interpolation="nearest")
        a.set_ylabel(f"{t}\n({v.shape[1]} ch.)"); a.set_yticks([])
    ax[-1].set_xlabel("Hue of the stimulus (degrees)"); ax[-1].set_xticks(range(0, 361, 60))
    save(fig, "hue_tuning")


def hue_response(A):
    h, p = A["hues"], A["hue_prob"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 2.6), sharex=True, height_ratios=[4, 1])
    styles = {"red": "-", "orange": "--", "yellow": "-.", "green": "-", "blue": "--", "purple": "-."}
    for c, ls in styles.items():
        v = p[:, CLASSES.index(c)]
        a.plot(h, v, ls, color="black")
        (h0, h1), _, _ = HSV_RANGES[c]
        a.text({"red": 0, "orange": 28}.get(c, (h0 + h1) / 2), 1.03 if c != "orange" else 1.12, c.capitalize(), ha="left" if c == "red" else "center", fontsize=7)
        for s in ((h0, h1), (h0 + 360, h1 + 360)):
            lo, hi = max(s[0], 0), min(s[1], 360)
            if lo < hi: b.barh(0, hi - lo, left=lo, color="0.6", ec="black", lw=0.5, height=0.7)
    a.set_ylabel("Class probability"); a.set_ylim(0, 1.2); a.set_yticks([0, .5, 1])
    b.set_yticks([0], ["Generator"]); b.set_ylim(-.6, .6); b.spines["left"].set_visible(False); b.tick_params(axis="y", length=0)
    b.set_xlim(0, 360); b.set_xticks(range(0, 361, 60)); b.set_xlabel("Hue of the stimulus (degrees)")
    save(fig, "hue_response")


def probes(R):
    fig, a = plt.subplots(figsize=(COL, 2.1)); q = np.arange(5)
    for t, ls, mk, fc, n in (("trained", "-", "o", "black", "Trained network"), ("random", "--", "s", "white", "Random weights")):
        v = [R["probe"][t][k] for k in STAGES]
        a.errorbar(q, [100 * d["mean"] for d in v], [100 * d["std"] for d in v], fmt=ls, marker=mk, mfc=fc,
                   color="black", ms=5, capsize=2, label=n)
    a.set_xticks(q, STAGE_LBL); a.set_ylabel("Probe accuracy (%)"); a.legend(); a.grid(axis="y", color="0.9", lw=.5)
    save(fig, "probes")


def class_means(A):
    fig, ax = plt.subplots(5, 1, figsize=(COL, 4.4))
    for a, k, t in zip(ax, STAGES, STAGE_LBL):
        v = A[f"classmean_{k}"]; v = v[:, v.max(0) > 1e-6]; v = v / v.max(0)
        v = v[:, np.lexsort((-v.max(0), v.argmax(0)))]
        a.imshow(v, aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        a.set_yticks(range(8), CAP, fontsize=5.5); a.set_xticks([]); a.set_title(f"{t} ({v.shape[1]} channels)", fontsize=8)
        a.tick_params(length=0)
    save(fig, "class_means")


def main():
    for d in ("paper", "color", "feature_maps_full"): (VIS / d).mkdir(parents=True, exist_ok=True)
    A = np.load(RESULTS / "analysis_arrays.npz")
    R = json.load(open(RESULTS / "analysis.json")); m = json.load(open(RESULTS / "metrics.json"))
    x, y = (t.numpy() for t in load("test")); net = load_model(MODELS / f"colornet_seed{SEEDS[0]}.pt")
    samples(x, y); architecture(); curves(); confusion(m); filters(A); weights(A)
    feature_maps(net, x, y); cams(net, x, y); hue_tuning(A); hue_response(A); probes(R); class_means(A)
    print("figures written to", VIS)


if __name__ == "__main__":
    main()
