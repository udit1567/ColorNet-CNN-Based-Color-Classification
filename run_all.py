"""Runs the full pipeline: python run_all.py [--from STAGE]
Stages: data, train, evaluate, analyze, figures, paper."""
import argparse, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from colornet.config import SEEDS

STAGES = [("data", [["generate_data"]]), ("train", [["train", "--seed", str(s)] for s in SEEDS]),
          ("evaluate", [["evaluate"]]), ("analyze", [["analyze"]]), ("figures", [["figures"]]), ("paper", [["paper"]])]
names = [n for n, _ in STAGES]
ap = argparse.ArgumentParser(); ap.add_argument("--from", dest="start", choices=names, default="data")
start = names.index(ap.parse_args().start)
env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
for name, cmds in STAGES[start:]:
    print(f"== {name}", flush=True)
    for c in cmds:
        subprocess.run([sys.executable, "-m", f"colornet.{c[0]}", *c[1:]], check=True, env=env, cwd=ROOT)
