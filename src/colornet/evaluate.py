"""Test-set evaluation of every trained seed, plus non-convolutional baselines."""
import csv, json
import numpy as np, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .config import *
from .data import load, metadata
from .model import load_model


@torch.no_grad()
def logits(model, x):
    return torch.cat([model(b) for b in x.split(200)])


def rgb_hist(x, bins=4):
    q = (x * bins).long().clamp(max=bins - 1)
    code = (q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2]).flatten(1)
    return np.stack([np.bincount(c, minlength=bins ** 3) for c in code.numpy()]) / code.shape[1]


def main():
    RESULTS.mkdir(exist_ok=True)
    x, y = load("test"); yn = y.numpy()
    out = dict(seeds={})
    for s in SEEDS:
        z = logits(load_model(MODELS / f"colornet_seed{s}.pt"), x)
        p, r, f, n = precision_recall_fscore_support(yn, z.argmax(1).numpy(), labels=range(8))
        out["seeds"][s] = dict(
            accuracy=float((z.argmax(1) == y).float().mean()),
            loss=float(torch.nn.functional.cross_entropy(z, y)),
            macro_f1=float(f.mean()), precision=p.tolist(), recall=r.tolist(), f1=f.tolist(),
            confusion=confusion_matrix(yn, z.argmax(1).numpy()).tolist())
        if s == SEEDS[0]:
            prob = z.softmax(1)
            with open(RESULTS / "test_predictions.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["file", "label", "predicted", "confidence", "correct"])
                for m, q in zip(metadata("test"), prob):
                    k = CLASSES[int(q.argmax())]
                    w.writerow([m["file"], m["label"], k, f"{q.max():.4f}", int(k == m["label"])])
    for k in ("accuracy", "loss", "macro_f1"):
        v = [d[k] for d in out["seeds"].values()]
        out[k] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)))

    xt, yt = load("train")
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    m, mt = x.mean((2, 3)).numpy(), xt.mean((2, 3)).numpy()
    h, ht = rgb_hist(x), rgb_hist(xt)
    out["baselines"] = {
        "Mean RGB + logistic regression": float(lr().fit(mt, yt).score(m, yn)),
        "RGB histogram + logistic regression": float(lr().fit(ht, yt).score(h, yn)),
        "RGB histogram + random forest": float(
            RandomForestClassifier(300, random_state=0, n_jobs=4).fit(ht, yt).score(h, yn)),
    }
    json.dump(out, open(RESULTS / "metrics.json", "w"), indent=2)
    print({k: v["accuracy"] for k, v in out["seeds"].items()}, out["accuracy"], out["baselines"])


if __name__ == "__main__":
    main()
