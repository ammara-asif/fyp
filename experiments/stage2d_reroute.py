#!/usr/bin/env python3
"""
Re-evaluate a saved Stage 2c/2d system under different ROUTING settings, without
retraining. The settings this tool changes only matter at test time: lr_temp, shrink,
knn, shared_block, lr_block, signals, evidence, route_temp. Training is untouched,
so tuning them costs one evaluation each.

The checkpoint is written by `stage2c.py --save-ckpt` (final.pt). The evaluation
data is rebuilt exactly as in that run (same seed, class order, stream, and the same
validation split when the run used --val).

    python experiments/stage2d_reroute.py --ckpt RUN/final.pt \
        --grid '[{}, {"lr_temp": 0.5}, {"knn": 10}]' --out RUN/reroute.json
"""

from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from stage2 import Data, build_stream                        # noqa: E402
from stage2b import carve_validation                         # noqa: E402
from stage2c import ROUTERS, load_system                     # noqa: E402

EVAL_ONLY = {"lr_temp", "shrink", "knn", "shared_block", "lr_block", "signals",
             "evidence", "route_temp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--grid", required=True,
                    help="JSON list of dicts of evaluation-only overrides; {} = as trained")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    grid = json.loads(args.grid)
    bad = sorted({k for g in grid for k in g} - EVAL_ONLY)
    if bad:
        raise SystemExit(f"not evaluation-only settings: {bad} (allowed: {sorted(EVAL_ONLY)})")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = dict(st["config"])
    torch.manual_seed(cfg["seed"])
    data = Data(device, cfg["data_root"], cfg["fake_data"], cfg["seed"])
    tasks, test_idx = build_stream(data, cfg["stream"], cfg["n_tasks"], cfg["classes_per_task"],
                                   cfg["seed"], order=st["order"])
    if cfg.get("val"):
        test_idx = carve_validation(data, tasks, cfg["val_frac"], cfg["seed"])
    groups = []
    for t in tasks:
        if t["group"] not in groups:
            groups.append(t["group"])

    results = []
    for over in grid:
        a = Namespace(**{**cfg, **over})
        system = load_system(Path(args.ckpt), a, data, device)
        acc, routing = system.evaluate(test_idx, groups)
        row = dict(overrides=over)
        for r in ROUTERS:
            row[f"final_acc_{r}"] = float(np.mean(list(acc[r].values())))
            row[f"routing_{r}"] = routing[r]
        results.append(row)
        print(f"{json.dumps(over):<40} acc soft {row['final_acc_soft']:6.2f}  "
              f"routing soft {row['routing_soft']:6.2f}", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
