"""Layer-wise analysis of the trained networks. Scalars go to results/analysis.json and the
arrays needed for plotting to results/analysis_arrays.npz (figures.py only draws)."""
import json
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .config import *
from .data import load, load_masks, metadata
from .generate_data import hsv_rgb
from .model import LAYERS, load_model

DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
STAGES = LAYERS + ["fc1"]
ms = lambda v: dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)))


@torch.no_grad()
def acc(model, x, y, edit=None):
    return sum((model(a, edit=edit).argmax(1) == b).sum().item()
               for a, b in zip(x.split(400), y.split(400))) / len(x)


@torch.no_grad()
def pooled(model, x):
    """Spatially averaged activation of every channel at every stage."""
    parts = []
    for b in x.split(400):
        c = {}; model(b, capture=c)
        parts.append({k: (v.mean((2, 3)) if v.ndim == 4 else v).cpu() for k, v in c.items()})
    return {k: torch.cat([p[k] for p in parts]).numpy() for k in STAGES}


def probe(ftr, ytr, fte, yte):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(clf.fit(ftr, ytr).score(fte, yte))


def selectivity(f, y):
    """Class selectivity index per channel: (max - mean of rest) / (max + mean of rest)."""
    m = np.stack([f[y == c].mean(0) for c in range(8)])
    alive = m.max(0) > 1e-6
    top = m.max(0); rest = (m.sum(0) - top) / 7
    return ((top - rest) / (top + rest + 1e-12))[alive], m


def interventions(x, masks, meta):
    g = torch.Generator().manual_seed(0)
    M = torch.from_numpy(masks)[:, None].to(x.device).float()
    n, c, h, w = x.shape
    perm = torch.stack([torch.randperm(h * w, generator=g) for _ in range(n)]).to(x.device)
    gray = (x * torch.tensor([0.299, 0.587, 0.114], device=x.device).view(1, 3, 1, 1)).sum(1, True)
    return {
        "Unmodified": x,
        "Luminance only (grayscale)": gray.expand(-1, 3, -1, -1),
        "Pixels spatially shuffled": x.flatten(2).gather(2, perm[:, None].expand(-1, 3, -1)).view_as(x),
        "Background set to mid-gray": x * M + 0.5 * (1 - M),
        "Object set to mid-gray": x * (1 - M) + 0.5 * M,
    }


def gradcam(model, x, target=None):
    """Grad-CAM at each convolutional stage, up-sampled to image size. Returns dict of N,H,W."""
    c = {}
    z = model(x.requires_grad_(True), capture=c)
    t = z.argmax(1) if target is None else target
    grads = torch.autograd.grad(z.gather(1, t[:, None]).sum(), [c[k] for k in LAYERS])
    out = {}
    for k, g in zip(LAYERS, grads):
        cam = torch.relu((g.mean((2, 3), keepdim=True) * c[k]).sum(1, keepdim=True))
        out[k] = torch.nn.functional.interpolate(cam, size=(IMG, IMG), mode="bilinear",
                                                 align_corners=False)[:, 0].detach()
    return out


def disc(rgb, r=18, bg=0.5):
    yy, xx = np.mgrid[0:IMG, 0:IMG]
    m = ((yy - 31.5) ** 2 + (xx - 31.5) ** 2 <= r * r)[..., None]
    return torch.from_numpy(np.where(m, rgb, bg)).permute(2, 0, 1).float()


def main():
    (xt, yt), (x, y) = load("train"), load("test")
    masks, meta = load_masks("test"), metadata("test")
    yn, ytn = y.numpy(), yt.numpy()
    xt, x, y = xt.to(DEV), x.to(DEV), y.to(DEV)
    R, A = {}, {}
    nets = {s: load_model(MODELS / f"colornet_seed{s}.pt").to(DEV) for s in SEEDS}
    inits = {s: load_model(MODELS / f"init_seed{s}.pt") for s in SEEDS}
    net = nets[SEEDS[0]]

    # 1. Linear probes on pooled activations: trained versus randomly initialised networks.
    P = {"trained": {k: [] for k in STAGES}, "random": {k: [] for k in STAGES}}
    S = {k: [] for k in STAGES}
    for s in SEEDS:
        # Batch-norm statistics of the untrained network are calibrated on training images.
        rnd = inits[s].to(DEV).train()
        for m in rnd.modules():
            if isinstance(m, torch.nn.BatchNorm2d): m.momentum = None
        with torch.no_grad():
            for b in xt[torch.randperm(len(xt), generator=torch.Generator().manual_seed(s))[:2000]].split(400): rnd(b)
        rnd.eval()
        for tag, m in (("trained", nets[s]), ("random", rnd)):
            a, b = pooled(m, xt), pooled(m, x)
            for k in STAGES:
                P[tag][k].append(probe(a[k], ytn, b[k], yn))
            if tag == "trained":
                for k in STAGES:
                    si, cm = selectivity(b[k], yn)
                    S[k].append(float(si.mean()))
                    if s == SEEDS[0]: A[f"classmean_{k}"] = cm
    R["probe"] = {t: {k: ms(v) for k, v in d.items()} for t, d in P.items()}
    R["selectivity"] = {k: ms(v) for k, v in S.items()}

    # 2. Input interventions and distractor subsets.
    iv = interventions(x, masks, meta)
    R["interventions"] = {k: ms([acc(n, v, y) for n in nets.values()]) for k, v in iv.items()}
    has = torch.tensor([bool(m["distractor"]) for m in meta], device=DEV)
    R["distractor"] = {t: ms([acc(n, x[i], y[i]) for n in nets.values()])
                       for t, i in (("present", has), ("absent", ~has))}
    R["distractor"]["n_present"] = int(has.sum())
    gz = torch.cat([net(b).argmax(1) for b in iv["Luminance only (grayscale)"].split(400)]).cpu().numpy()
    R["gray_recall"] = {c: float((gz[yn == i] == i).mean()) for i, c in enumerate(CLASSES)}

    # 3. Channel ablation: activations replaced by the channel's mean over the test images.
    base = acc(net, x, y); means = pooled(net, x)
    R["ablation"] = {}
    rng = np.random.default_rng(0)
    for k in STAGES:
        mu = torch.from_numpy(means[k].mean(0)).to(DEV); C = len(mu)

        def edit(idx):
            def f(h):
                h = h.clone(); shp = (1, -1) + (1,) * (h.ndim - 2)
                h[:, idx] = mu[idx].view(shp); return h
            return {k: f}
        single = np.array([base - acc(net, x, y, edit([c])) for c in range(C)])
        half = [acc(net, x, y, edit(rng.choice(C, C // 2, replace=False).tolist())) for _ in range(20)]
        R["ablation"][k] = dict(channels=C, max_drop=float(single.max()), mean_drop=float(single.mean()),
                                half_acc=ms(half))
        A[f"single_{k}"] = single

    # 4. Weight statistics.
    W0 = torch.load(MODELS / f"init_seed{SEEDS[0]}.pt", weights_only=True)
    W1 = torch.load(MODELS / f"colornet_seed{SEEDS[0]}.pt", weights_only=True)
    R["weights"] = {}
    for k in STAGES + ["fc2"]:
        a, b = W0[f"{k}.weight"].numpy(), W1[f"{k}.weight"].numpy()
        R["weights"][k] = dict(n=int(b.size), std_init=float(a.std()), std_trained=float(b.std()),
                               rel_change=float(np.linalg.norm(b - a) / np.linalg.norm(a)))
        A[f"w0_{k}"], A[f"w1_{k}"] = a, b

    def chroma(w):   # energy fraction orthogonal to the achromatic axis (1,1,1); 2/3 if isotropic
        e = (w ** 2).sum((1, 2, 3)); lum = (w.sum(1) ** 2 / 3).sum((1, 2))
        return 1 - lum / e

    def dc(w):       # energy fraction carried by the spatially uniform (blob) component
        return (w.sum((2, 3)) ** 2 / (w.shape[2] * w.shape[3])).sum(1) / (w ** 2).sum((1, 2, 3))
    R["conv1"] = {}
    for tag, fmt in (("init", "init_seed{}.pt"), ("trained", "colornet_seed{}.pt")):
        w = [torch.load(MODELS / fmt.format(s), weights_only=True)["conv1.weight"].numpy() for s in SEEDS]
        R["conv1"][tag] = dict(chroma=ms([chroma(v).mean() for v in w]), dc=ms([dc(v).mean() for v in w]))
    A["chroma"], A["dc"] = chroma(A["w1_conv1"]), dc(A["w1_conv1"])

    # 5. Grad-CAM localisation: share of map energy inside the object mask.
    cams = [gradcam(net, b.clone()) for b in x.split(300)]
    area = masks.mean((1, 2)); R["gradcam"] = dict(mask_area=float(area.mean()))
    M = torch.from_numpy(masks).to(DEV)
    for k in LAYERS:
        c = torch.cat([d[k] for d in cams]); tot = c.sum((1, 2)); ok = tot > 0
        R["gradcam"][k] = dict(inside=float(((c * M).sum((1, 2))[ok] / tot[ok]).mean()), n=int(ok.sum()))

    # 6. Hue tuning on a noise-free disc over mid-gray (S = 0.85, V = 0.90).
    hues = np.arange(0, 360, 3)
    d = torch.stack([disc(hsv_rgb(h, 0.85, 0.90)) for h in hues]).to(DEV)
    c = {}
    with torch.no_grad(): A["hue_prob"] = net(d, capture=c).softmax(1).cpu().numpy()
    A["hues"] = hues
    probs = [n(d).softmax(1).detach().cpu().numpy() for n in nets.values()]
    A["hue_prob_all"] = np.stack(probs)
    R["hue_width"] = {}
    for k in STAGES:
        v = c[k]
        if v.ndim == 4:
            q = v.shape[2] // 2; v = v[:, :, q - 2:q + 2, q - 2:q + 2].mean((2, 3))
        v = v.cpu().numpy(); A[f"hue_{k}"] = v
        live = v.max(0) > 1e-3
        R["hue_width"][k] = dict(live=int(live.sum()), channels=int(len(live)),
            frac_above_half=float((v[:, live] > 0.5 * v[:, live].max(0)).mean()))
    # Predicted hue boundaries: where the arg-max class changes along the hue circle.
    fine = np.arange(0, 360, 0.5)
    d = torch.stack([disc(hsv_rgb(h, 0.85, 0.90)) for h in fine]).to(DEV)
    R["hue_boundaries"] = {}
    for s, n in nets.items():
        with torch.no_grad(): a = n(d).argmax(1).cpu().numpy()
        R["hue_boundaries"][s] = [[float(fine[i]), CLASSES[a[i - 1]], CLASSES[a[i]]]
                                  for i in range(len(a)) if a[i] != a[i - 1]]

    json.dump(R, open(RESULTS / "analysis.json", "w"), indent=2)
    np.savez_compressed(RESULTS / "analysis_arrays.npz", **A)


if __name__ == "__main__":
    main()
