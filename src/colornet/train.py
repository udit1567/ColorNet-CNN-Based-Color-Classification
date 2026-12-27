"""Train ColorNet for one seed: python -m colornet.train --seed 42
The checkpoint with the lowest validation loss is kept; the test split is never read here."""
import argparse, csv, json, platform, time
import torch
from torch.nn import functional as F
from .config import *
from .data import load, channel_stats, augment
from .model import ColorNet


@torch.no_grad()
def score(model, x, y):
    model.eval()
    out = torch.cat([model(b) for b in x.split(256)])
    return F.cross_entropy(out, y).item(), (out.argmax(1) == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEEDS[0])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                    else "cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True); LOGS.mkdir(exist_ok=True)
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    (xt, yt), (xv, yv) = load("train"), load("val")
    model = ColorNet(*channel_stats(xt))
    torch.save(model.state_dict(), MODELS / f"init_seed{a.seed}.pt")
    model.to(a.device)
    xt, yt, xv, yv = (t.to(a.device) for t in (xt, yt, xv, yv))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * -(-len(xt) // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    log, best, t0 = [], (float("inf"), -1), time.time()
    with open(LOGS / f"train_seed{a.seed}.log", "w") as txt:
        for ep in range(1, EPOCHS + 1):
            model.train()
            tot = hit = 0.0
            for idx in torch.randperm(len(xt), generator=gen).split(BATCH):
                idx = idx.to(a.device)
                xb, yb = augment(xt[idx], gen), yt[idx]
                out = model(xb)
                loss = F.cross_entropy(out, yb)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += loss.detach() * len(idx); hit += (out.argmax(1) == yb).sum()
            vl, va = score(model, xv, yv)
            row = dict(epoch=ep, train_loss=float(tot) / len(xt), train_acc=float(hit) / len(xt),
                       val_loss=vl, val_acc=va, lr=sched.get_last_lr()[0], seconds=time.time() - t0)
            log.append(row)
            if vl < best[0]:
                best = (vl, ep)
                torch.save({k: v.cpu() for k, v in model.state_dict().items()},
                           MODELS / f"colornet_seed{a.seed}.pt")
            line = "seed {} ".format(a.seed) + " ".join(
                f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
            print(line, flush=True); txt.write(line + "\n")
    with open(LOGS / f"history_seed{a.seed}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, log[0].keys()); w.writeheader(); w.writerows(log)
    json.dump(dict(seed=a.seed, best_epoch=best[1], best_val_loss=best[0],
                   best_val_acc=log[best[1] - 1]["val_acc"], seconds=time.time() - t0,
                   device=a.device, torch=torch.__version__, platform=platform.platform()),
              open(LOGS / f"run_seed{a.seed}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
