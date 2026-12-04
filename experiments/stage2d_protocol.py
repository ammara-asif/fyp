#!/usr/bin/env python3
"""
Stage 2d protocol: settle every setting of the Stage 2c system by a rule fixed in
advance, then run the headline comparison once on the test set.

Every setting gets one of three kinds of reason (written to rationale.json and
rationale.md, with the numbers behind it):
    D  derived      follows from the data, the architecture or another setting
    T  tuned        chosen on the validation split by the rule below
    I  insensitive  swept; no value differs from the default by more than noise,
                    so the default is kept and the sweep is the evidence

PROTOCOL CONSTANTS (and why)
    validation      10% of each class's training images held out; tuning runs see
                    only the first VAL_TASKS=10 of the 20 tasks (tune on the early part
                    of the stream, as in Chaudhry et al. 2019, A-GEM). The test set is
                    not touched until the `final` block.
    seeds           TUNE_SEEDS=2 per setting: the fewest that give a within-setting
                    variance. FINAL_SEEDS=5: the n for which the 95% CI half-width
                    t(n-1)*sd/sqrt(n) <= 1.5 points at the Stage 2c seed SD of ~1.5
                    (n=5 gives 2.78*1.5/2.24 = 1.86, n=4 gives 2.39 -- 5 is the
                    affordable minimum; the `final` block reports the n actually needed
                    from the observed SD).
    noise band      two settings are "tied" when their mean difference is below 2 SE
                    of a difference: 2 * sd_pooled * sqrt(2 / n_seeds), with sd_pooled
                    the within-setting SD pooled over the whole block (more stable than
                    any single setting's 2-seed SD).
    selection       highest validation mean; if the current default is tied with the
                    best, keep the default (I); otherwise take the best (T). For split
                    thresholds a tie goes to the setting with FEWER learners (same
                    accuracy with fewer parameters).
    saturation      (epochs) the smallest value whose next grid value does not improve
                    the metric by more than the noise band.
    grid edges      if the selected value is at an open edge of its grid, the grid is
                    extended one step (same ratio) and the block re-run, until the pick
                    is interior or a domain bound is hit.
    order           blocks run in the order of BLOCKS; each freezes its result, and every
                    later block runs with all frozen values (coordinate-wise search).

    python experiments/stage2d_protocol.py --list
    python experiments/stage2d_protocol.py --block epochs --jobs 3 --root /content/drive/MyDrive/fyp/stage2d
    python experiments/stage2d_protocol.py --all --jobs 3 --root ...
    python experiments/stage2d_protocol.py --block final --jobs 3 --root ...
    python experiments/stage2d_protocol.py --smoke --all            # fake data, minutes

Resumable: a run with a summary.json is never repeated, so a Colab disconnect costs at
most the runs that were in flight. Keep --root on Google Drive.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Queue

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(os.environ.get("STAGE2D_SCRIPT", ROOT / "experiments" / "stage2c.py"))  # env: testing only
REROUTE = Path(os.environ.get("STAGE2D_REROUTE", ROOT / "experiments" / "stage2d_reroute.py"))

VAL_TASKS = 10
TUNE_SEEDS = [0, 1]
FINAL_SEEDS = [0, 1, 2, 3, 4]
TARGET_HALF_WIDTH = 1.5          # points; see "seeds" above

# (trigger, arm). `lr` is tuned per network arm on the single learner; splitting
# systems built from that network inherit it (lr sets how a learner fits its own
# data; splitting decides WHICH data, not how it is fitted).
ARMS = {
    "never":             ("never",      "nested_a"),
    "pred_nested_a":     ("predictive", "nested_a"),
    "pred_flat":         ("predictive", "flat"),
    "pred_nested_heads": ("predictive", "nested_heads"),
    "pred_nested_2level": ("predictive", "nested_2level"),
    "pred_avg_control":  ("predictive", "avg_control"),
    "reactive":          ("reactive",   "nested_a"),
}
NETWORK_ARMS = ["nested_a", "flat", "nested_heads", "nested_2level", "avg_control"]

# Defaults the protocol starts from (the Stage 2c values). Thresholds start at the
# Stage 2c tuned values.
START = {
    "global": {"epochs": 5, "batch_size": 32, "grad_clip": 1.0, "check_every": 16,
               "n_class_grad": 0, "smooth": 2, "establish": "epoch",
               "anchors_per_class": 25, "n_check": 5, "replay": 16,
               "neg": 16, "dmg": 8, "lam_own": 1.0, "lam_ref": 0.5, "dmg_grids": "2,4",
               "refresh_on": "events", "refresh_steps": 5,
               "lr_temp": 1.0, "shrink": 0.2, "knn": 5, "shared_block": 3, "lr_block": 4},
    "per_arm": {
        "pred_nested_a": {"theta": 0.5}, "pred_flat": {"theta": 0.2},
        "pred_nested_heads": {"theta": 0.05}, "pred_nested_2level": {"theta": 0.5},
        "pred_avg_control": {"theta": 0.5}, "reactive": {"delta": 0.05},
    },
    "lr": {},                     # network arm -> lr; empty = the arm's yaml
}


def B(name, param, grid, arms, rule="select", metric="final_avg_acc", kind_if_flat="I",
      domain=(None, None), extend=False, per_arm=False, note=""):
    return dict(name=name, param=param, grid=grid, arms=arms, rule=rule, metric=metric,
                kind_if_flat=kind_if_flat, domain=domain, extend=extend, per_arm=per_arm,
                note=note)


SPLIT_ARMS = ["pred_nested_a", "pred_flat", "pred_nested_heads", "pred_nested_2level",
              "pred_avg_control"]

BLOCKS = [
    B("epochs", "epochs", [1, 2, 5, 10, 15], ["never"], rule="saturation", metric="new_task_acc",
      extend=True, domain=(1, None),
      note="passes per task: the smallest count at which the single network has finished "
           "learning a new task (new-task accuracy saturates)"),
    B("lr", "lr", [0.05, 0.1, 0.3, 0.5, 1.0], ["never"], per_arm=True, extend=True,
      domain=(0, None), note="tuned per network arm on the single learner; inherited by "
                             "the splitting systems built from that network"),
    B("batch", "batch_size", [16, 32, 64], ["never", "pred_nested_a"]),
    B("grad_clip", "grad_clip", [0.5, 1.0, 0], ["never", "pred_nested_a"],
      note="0 = no clipping; clipping was added in Stage 0 against EWC NaNs"),
    B("theta", "theta", [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9], SPLIT_ARMS, per_arm=True,
      kind_if_flat="T", domain=(0, 1),
      note="conflict = max(0, -cos) lies in [0, 1], so the grid covers the whole range"),
    B("delta", "delta", [0.02, 0.05, 0.1, 0.2, 0.3, 0.5], ["reactive"], per_arm=True,
      kind_if_flat="T", domain=(0, 1), extend=True,
      note="anchor-accuracy drop lies in [0, 1]"),
    B("check_every", "check_every", [8, 16, 32], ["pred_nested_a", "reactive"], extend=True,
      domain=(1, None)),
    B("n_class_grad", "n_class_grad", [8, 0], ["pred_nested_a"], kind_if_flat="D",
      note="0 = all stored replay images of the class (D: use all the evidence there is); "
           "8 shows how much the estimate depends on the sample size"),
    B("smooth", "smooth", [1, 2, 4], ["pred_nested_a", "reactive"]),
    B("establish", "establish", ["epoch", "checks"], ["pred_nested_a", "never"], kind_if_flat="D",
      note="epoch = absorbed after one full pass over the class's images (D); checks = the "
           "Stage 2c rule, after 6 checks, shown for comparison"),
    B("anchors", "anchors_per_class", [10, 25, 50], ["never", "pred_nested_a"],
      note="raw memory per class; every system gets the same memory (fairness)"),
    B("n_check", "n_check", [3, 5, 10], ["pred_nested_a", "reactive"]),
    B("replay", "replay", [8, 16, 32], ["never", "pred_nested_a"]),
    B("neg", "neg", [8, 16, 32], ["pred_nested_a"], metric="routing_soft"),
    B("dmg", "dmg", [4, 8, 16], ["pred_nested_a"], metric="routing_soft"),
    B("dmg_grids", "dmg_grids", ["2,4", "2", "4", "4,8"], ["pred_nested_a"], metric="routing_soft"),
    B("lam_own", "lam_own", [0.5, 1.0, 2.0], ["pred_nested_a"], metric="routing_soft"),
    B("lam_ref", "lam_ref", [0.25, 0.5, 1.0], ["pred_nested_a"], metric="routing_soft"),
    B("refresh_steps", "refresh_steps", [1, 5, 10], ["pred_nested_a"], metric="routing_soft"),
    B("refresh_on", "refresh_on", ["events", "steps"], ["pred_nested_a"], kind_if_flat="D",
      note="events = heads refreshed when the classes they separate change (D); steps = the "
           "Stage 2c schedule, every 200 global steps, shown for comparison"),
    # evaluation-only settings: tuned offline on saved validation systems, no retraining
    B("router", None, {"lr_temp": [0.5, 1.0, 2.0], "shrink": [0.05, 0.2, 0.5],
                       "knn": [1, 5, 10], "shared_block": [2, 3], "lr_block": [3, 4]},
      ["pred_nested_a", "reactive"], rule="offline", metric="routing_soft"),
]
BLOCK_NAMES = [b["name"] for b in BLOCKS]

# Final test-set rows: (arm key, stream, extra cli, row name)
FINAL = [
    ("pred_nested_a", "disjoint", [], None),
    ("reactive", "disjoint", [], None),
    ("never", "disjoint", [], None),
    ("pred_flat", "disjoint", [], None),
    ("pred_nested_heads", "disjoint", [], None),
    ("pred_nested_2level", "disjoint", [], None),
    ("pred_avg_control", "disjoint", [], None),
    ("pred_nested_a", "disjoint", ["--neg", "0", "--lam-ref", "0", "--refresh-scope", "none",
                                   "--signals", "own,shared,lr", "--evidence", "own"], "isolated"),
    ("pred_nested_a", "recurring", [], None),
    ("reactive", "recurring", [], None),
    ("never", "recurring", [], None),
]
# then, size-matched single networks: one per splitting row, nf chosen so the single
# network has the parameters that row's system ended with (mean over seeds)
MATCHED_FOR = ["pred_nested_a", "reactive"]


# =============================================================================
# state
# =============================================================================

class State:
    def __init__(self, root: Path):
        self.root = root
        self.path = root / "frozen.json"
        if self.path.exists():
            d = json.loads(self.path.read_text())
        else:
            d = dict(values=json.loads(json.dumps(START)), rationale={}, done=[])
        self.values, self.rationale, self.done = d["values"], d["rationale"], d["done"]

    def save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(dict(values=self.values, rationale=self.rationale,
                                             done=self.done), indent=2))

    def cli(self, arm_key, override=None):
        """Full command-line settings for one run of arm_key with everything frozen so far."""
        trig, arm = ARMS[arm_key]
        v = dict(self.values["global"])
        v.update(self.values["per_arm"].get(arm_key, {}))
        if arm in self.values["lr"]:
            v["lr"] = self.values["lr"][arm]
        v.update(override or {})
        if trig != "predictive":
            v.pop("theta", None)
        if trig != "reactive":
            v.pop("delta", None)
        out = ["--trigger", trig, "--arm", arm]
        for k, x in v.items():
            out += [f"--{k.replace('_', '-')}", str(x)]
        return out


def yaml_lr(arm):
    import yaml
    d = yaml.safe_load((ROOT / "configs" / "arm" / f"{arm}.yaml").read_text())
    return float(d.get("lr", 0.1))


def default_of(state, block, arm_key):
    p = block["param"]
    if p == "lr":
        arm = ARMS[arm_key][1]
        return state.values["lr"].get(arm, yaml_lr(arm))
    if block["per_arm"]:
        return state.values["per_arm"].get(arm_key, {}).get(p)
    return state.values["global"].get(p)


# =============================================================================
# running
# =============================================================================

def run_key(cmd):
    """A run's identity: its settings without --out, flags sorted (order-free)."""
    args = cmd[2:]
    pairs, i = [], 0
    while i < len(args):
        k = args[i]
        if i + 1 < len(args) and not args[i + 1].startswith("--"):
            v, i = args[i + 1], i + 2
        else:
            v, i = "", i + 1
        if k != "--out":
            pairs.append((k, v))
    return json.dumps(sorted(dict(pairs).items()))   # later flags win, as in argparse


def finished_runs(root):
    """key -> directory, for every finished run under root (read from stdout.log line 1)."""
    out = {}
    for s in root.rglob("summary.json"):
        log = s.parent / "stdout.log"
        if log.exists():
            first = log.read_text(errors="ignore").split("\n", 1)[0]
            if first.startswith("# "):
                out[run_key(first[2:].split(" "))] = s.parent
    return out


def run_queue(jobs, n_parallel, root=None):
    """jobs: list of (label, cmd, out_dir). Skips any with a summary.json, and copies
    the result of an identical run (same settings) instead of training it again."""
    if root is not None:
        done = finished_runs(root)
        for label, cmd, d in jobs:
            src = done.get(run_key(cmd))
            if src is not None and src != d and not (d / "summary.json").exists():
                d.mkdir(parents=True, exist_ok=True)
                (d / "stdout.log").write_text(f"# {' '.join(cmd)}\n# identical to {src}\n")
                (d / "summary.json").write_text((src / "summary.json").read_text())
                if (src / "final.pt").exists() and "--save-ckpt" in cmd:
                    (d / "final.pt").write_bytes((src / "final.pt").read_bytes())
    todo = [j for j in jobs if not (j[2] / "summary.json").exists()]
    print(f"  {len(jobs) - len(todo)} done, {len(todo)} to run, {n_parallel} in parallel", flush=True)
    if not todo:
        return []
    q, lock, st = Queue(), threading.Lock(), {"done": 0, "failed": []}
    for j in todo:
        q.put(j)

    def worker():
        while True:
            try:
                label, cmd, d = q.get_nowait()
            except Exception:
                return
            try:
                d.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                with (d / "stdout.log").open("w") as lf:
                    lf.write("# " + " ".join(cmd) + "\n")
                    lf.flush()
                    r = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
                ok = r.returncode == 0 and (d / "summary.json").exists()
                with lock:
                    st["done"] += 1
                    if not ok:
                        st["failed"].append(str(d))
                    print(f"  [{st['done']}/{len(todo)}] {'OK  ' if ok else 'FAIL'} {label}  "
                          f"{(time.time() - t0) / 60:.1f}m", flush=True)
            finally:
                q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(n_parallel)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return st["failed"]


def base_cmd(args, val=True):
    if args.smoke:
        return ["--fake-data", "--n-tasks", "6", "--epochs", "2"] + (["--val"] if val else [])
    return (["--val", "--n-tasks", str(VAL_TASKS)] if val else [])


def tune_dir(state, block, arm_key, value, seed):
    return state.root / "tune" / block["name"] / arm_key / f"{block['param']}={value}" / f"seed{seed}"


def read(d):
    s = d / "summary.json"
    return json.loads(s.read_text()) if s.exists() else None


# =============================================================================
# selection
# =============================================================================

def band(per_setting, n):
    """Noise band = 2 SE of a difference, with the SD pooled over the block."""
    var = [np.var(v, ddof=1) for v in per_setting if len(v) > 1]
    if not var:
        return 0.0, 0.0
    sd = math.sqrt(float(np.mean(var)))
    return 2 * sd * math.sqrt(2 / n), sd


def decide(block, grid, means, learners, default, bnd):
    """Returns (pick, kind, reason)."""
    if block["rule"] == "saturation":
        order = sorted(range(len(grid)), key=lambda i: grid[i])
        for a, b in zip(order, order[1:]):
            if means[b] - means[a] <= bnd:
                return grid[a], "T", (f"smallest value whose next step ({grid[b]}) gains "
                                      f"{means[b] - means[a]:+.2f} <= noise band {bnd:.2f}")
        return grid[order[-1]], "T", "still improving at the top of the grid (extend the grid)"
    best = int(np.argmax(means))
    tied = [i for i in range(len(grid)) if means[best] - means[i] <= bnd]
    flat = len(tied) == len(grid)
    if block["param"] in ("theta", "delta"):
        pick = min(tied, key=lambda i: (learners[i], -means[i]))
        reason = (f"best {grid[best]} ({means[best]:.2f}); {len(tied)} within the noise band "
                  f"{bnd:.2f}; fewest learners among them")
        return grid[pick], "T", reason
    if default in grid and grid.index(default) in tied:
        kind = block["kind_if_flat"] if flat else "T"
        if flat and kind == "I":
            reason = f"all values within the noise band {bnd:.2f} of the best: default kept"
        else:
            reason = (f"default {default} within the noise band {bnd:.2f} of the best "
                      f"({grid[best]}, {means[best]:.2f}): default kept")
        return default, kind, reason
    return grid[best], "T", (f"best {grid[best]} ({means[best]:.2f}); default "
                             f"{default} outside the noise band {bnd:.2f}")


def at_open_edge(block, grid, pick):
    """Next grid value beyond `pick` if pick sits at an open edge, else None.
    The step keeps the ratio of the two outermost values; integer grids stay integer.
    A saturation rule only ever extends upwards (picking the top = still improving)."""
    if not block["extend"] or not all(isinstance(g, (int, float)) and not isinstance(g, bool)
                                      for g in grid):
        return None
    g = sorted(x for x in grid if x > 0)
    if len(g) < 2:
        return None
    ints = all(isinstance(x, int) for x in grid)
    lo, hi = block["domain"]
    nxt = None
    if pick == g[-1]:
        nxt = g[-1] * (g[-1] / g[-2])
        nxt = max(int(math.ceil(nxt)), g[-1] + 1) if ints else round(nxt, 6)
        if hi is not None and nxt > hi:
            return None
    elif pick == g[0] and block["rule"] != "saturation":
        nxt = g[0] / (g[1] / g[0])
        nxt = min(int(math.floor(nxt)), g[0] - 1) if ints else round(nxt, 6)
        if (lo is not None and nxt <= lo) or nxt <= 0:
            return None
    return nxt


# =============================================================================
# blocks
# =============================================================================

def run_block(state, block, args):
    if block["rule"] == "offline":
        return run_router(state, block, args)
    seeds = [0] if args.smoke else list(range(args.tune_seeds))
    arm_keys = block["arms"]
    if block["name"] == "lr":
        arm_keys = [f"lr:{a}" for a in NETWORK_ARMS]
    grid = list(block["grid"])
    for _round in range(4):
        jobs = []
        for ak in arm_keys:
            run_arm = "never" if ak.startswith("lr:") else ak
            for v in grid:
                over = {block["param"]: v}
                if ak.startswith("lr:"):
                    cli = state.cli(run_arm, over)
                    cli[cli.index("--arm") + 1] = ak[3:]
                else:
                    cli = state.cli(ak, over)
                for s in seeds:
                    d = tune_dir(state, block, ak.replace(":", "_"), v, s)
                    cmd = [sys.executable, str(SCRIPT), *cli, "--stream", "disjoint",
                           "--seed", str(s), "--out", str(d), *base_cmd(args)]
                    jobs.append((f"{block['name']} {ak} {block['param']}={v} s{s}", cmd, d))
        print(f"\n== block {block['name']} (grid {grid})", flush=True)
        failed = run_queue(jobs, args.jobs, state.root)
        if failed:
            print("  failed runs (see stdout.log):", *failed, sep="\n    ")
            return False

        # decide, per arm if the setting is per arm, else on the pooled arms
        results, extend_to = {}, None
        for ak in arm_keys:
            per, lrn = [], []
            for v in grid:
                rs = [read(tune_dir(state, block, ak.replace(":", "_"), v, s)) for s in seeds]
                per.append([r[block["metric"]] for r in rs])
                lrn.append(float(np.mean([r["n_modules"] for r in rs])))
            results[ak] = (per, lrn)
        bnd, sd = band([p for per, _ in results.values() for p in per], len(seeds))
        picks = {}
        if block["per_arm"] or block["name"] == "lr":
            for ak, (per, lrn) in results.items():
                means = [float(np.mean(p)) for p in per]
                key = ak[3:] if ak.startswith("lr:") else ak
                dflt = (state.values["lr"].get(key, yaml_lr(key)) if ak.startswith("lr:")
                        else default_of(state, block, ak))
                picks[ak] = decide(block, grid, means, lrn, dflt, bnd) + (means, lrn)
        else:
            # one global value: average the arms' means (each arm weighted equally)
            means = [float(np.mean([np.mean(results[ak][0][i]) for ak in arm_keys]))
                     for i in range(len(grid))]
            lrn = [float(np.mean([results[ak][1][i] for ak in arm_keys])) for i in range(len(grid))]
            picks["*"] = decide(block, grid, means, lrn, default_of(state, block, arm_keys[0]),
                                bnd) + (means, lrn)
        for ak, (pick, kind, reason, means, lrn) in picks.items():
            nxt = at_open_edge(block, grid, pick)
            if nxt is not None and nxt not in grid:
                extend_to = nxt
        if extend_to is None:
            break
        print(f"  pick at an open grid edge -> extending grid with {extend_to}", flush=True)
        grid = sorted(grid + [extend_to])

    # freeze
    for ak, (pick, kind, reason, means, lrn) in picks.items():
        if block["name"] == "lr":
            state.values["lr"][ak[3:]] = pick
            key = f"lr[{ak[3:]}]"
        elif block["per_arm"]:
            state.values["per_arm"].setdefault(ak, {})[block["param"]] = pick
            key = f"{block['param']}[{ak}]"
        else:
            state.values["global"][block["param"]] = pick
            key = block["param"]
        state.rationale[key] = dict(
            value=pick, kind=kind, reason=reason, block=block["name"], metric=block["metric"],
            grid=grid, means=[round(m, 3) for m in means], learners=[round(x, 2) for x in lrn],
            noise_band=round(bnd, 3), pooled_sd=round(sd, 3), seeds=seeds,
            arms=block["arms"] if ak == "*" else [ak], note=block["note"])
        print(f"  {key} = {pick}  [{kind}] {reason}", flush=True)
    if block["name"] not in state.done:
        state.done.append(block["name"])
    state.save()
    return True


def run_router(state, block, args):
    """Train each arm once on validation with --save-ckpt, then re-evaluate every
    router setting (one at a time around the frozen values) without retraining."""
    seeds = [0] if args.smoke else list(range(args.tune_seeds))
    jobs, ckpts = [], []
    for ak in block["arms"]:
        for s in seeds:
            d = state.root / "tune" / "router" / ak / f"seed{s}"
            cmd = [sys.executable, str(SCRIPT), *state.cli(ak), "--stream", "disjoint",
                   "--seed", str(s), "--out", str(d), "--save-ckpt", *base_cmd(args)]
            jobs.append((f"router-train {ak} s{s}", cmd, d))
            ckpts.append((ak, s, d))
    print("\n== block router (train once, then re-evaluate offline)", flush=True)
    if run_queue(jobs, args.jobs, state.root):
        return False
    space = block["grid"]
    cache = {}

    def scores(ak, s, d, overs):
        """Metric for each override dict, re-evaluating only the ones not yet cached."""
        out = d / "reroute.json"
        have = json.loads(out.read_text()) if out.exists() else []
        missing = [o for o in overs if not any(r["overrides"] == o for r in have)]
        if missing:
            tmp = d / "reroute_new.json"
            cmd = [sys.executable, str(REROUTE), "--ckpt", str(d / "final.pt"),
                   "--grid", json.dumps(missing), "--out", str(tmp)]
            if subprocess.run(cmd, cwd=ROOT).returncode:
                raise RuntimeError(f"reroute failed for {d}")
            have += json.loads(tmp.read_text())
            out.write_text(json.dumps(have, indent=2))
        return [next(r[block["metric"]] for r in have if r["overrides"] == o) for o in overs]

    # one setting at a time, around the frozen values; each grid is extended at an open
    # edge like any other block (domains: shrink in (0,1); block indices 1..4)
    domains = {"lr_temp": (0, None), "shrink": (0, 1), "knn": (1, None),
               "shared_block": (1, 4), "lr_block": (1, 4)}
    for k, vs in space.items():
        dflt = state.values["global"].get(k)
        vals = [dflt] + [v for v in vs if v != dflt]
        for _round in range(4):
            per_arm_means, per = [], []
            for ak in block["arms"]:
                rows = []
                for s in seeds:
                    d = state.root / "tune" / "router" / ak / f"seed{s}"
                    rows.append(scores(ak, s, d, [{} if v == dflt else {k: v} for v in vals]))
                rows = [list(x) for x in zip(*rows)]            # per value: [seed scores]
                per += rows
                per_arm_means.append([float(np.mean(x)) for x in rows])
            bnd, sd = band(per, len(seeds))
            means = [float(np.mean([m[i] for m in per_arm_means])) for i in range(len(vals))]
            pick, kind, reason = decide(dict(block, param=k), vals, means, [0] * len(vals),
                                        dflt, bnd)
            nxt = at_open_edge(dict(block, extend=True, rule="select", domain=domains[k]),
                               vals, pick)
            if nxt is None or nxt in vals:
                break
            print(f"  {k}: pick {pick} at an open grid edge -> adding {nxt}", flush=True)
            vals.append(nxt)
        state.values["global"][k] = pick
        state.rationale[k] = dict(value=pick, kind=kind, reason=reason, block="router",
                                  metric=block["metric"], grid=vals,
                                  means=[round(m, 3) for m in means], noise_band=round(bnd, 3),
                                  pooled_sd=round(sd, 3), seeds=seeds, arms=block["arms"],
                                  note="evaluation only: tuned offline on saved systems, one "
                                       "setting at a time around the frozen values")
        print(f"  {k} = {pick}  [{kind}] {reason}", flush=True)
    if "router" not in state.done:
        state.done.append("router")
    state.save()
    return True


# =============================================================================
# final
# =============================================================================

def params_for_nf(nf):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "experiments"))
    from stage2c import OwnedResNet
    from src.utils import count_params
    return count_params(OwnedResNet(num_classes=100, nf=nf))


def matched_nf(target):
    """Smallest-error width for a single network with `target` parameters."""
    best = None
    nf = 20
    while True:
        p = params_for_nf(nf)
        err = abs(p - target)
        if best is None or err < best[1]:
            best = (nf, err, p)
        if p > target:
            break
        nf += 1
    return best[0], best[2]


def run_final(state, args):
    seeds = [0] if args.smoke else FINAL_SEEDS
    root = state.root / "final"
    jobs = []

    def add(ak, stream, extra, tag):
        name = f"{ak}_{stream}" + (f"_{tag}" if tag else "")
        for s in seeds:
            d = root / name / f"seed{s}"
            cmd = [sys.executable, str(SCRIPT), *state.cli(ak), *extra, "--stream", stream,
                   "--seed", str(s), "--out", str(d), *base_cmd(args, val=False)]
            jobs.append((f"final {name} s{s}", cmd, d))
        return name

    for ak, stream, extra, tag in FINAL:
        add(ak, stream, extra, tag)
    print("\n== block final (TEST set)", flush=True)
    if run_queue(jobs, args.jobs, state.root):
        return False
    jobs = []
    for ak in MATCHED_FOR:
        for stream in ("disjoint", "recurring"):
            rs = [read(root / f"{ak}_{stream}" / f"seed{s}") for s in seeds]
            target = float(np.mean([r["params"] for r in rs]))
            nf, p = matched_nf(target)
            print(f"  single network matched to {ak} {stream}: {target / 1e6:.2f}M -> nf={nf} "
                  f"({p / 1e6:.2f}M)")
            add("never", stream, ["--nf", str(nf)], f"matched_{ak}_nf{nf}")
    if run_queue(jobs, args.jobs, state.root):
        return False
    # how many seeds the observed spread actually needs
    from scipy import stats
    need = {}
    for d in sorted(root.iterdir()):
        rs = [read(d / f"seed{s}") for s in seeds]
        xs = [r["final_avg_acc"] for r in rs if r]
        if len(xs) > 1:
            sd = float(np.std(xs, ddof=1))
            n = 2
            while stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n) > TARGET_HALF_WIDTH and n < 50:
                n += 1
            need[d.name] = dict(sd=round(sd, 3), seeds_run=len(xs), seeds_needed=n)
    (root / "seeds_needed.json").write_text(json.dumps(need, indent=2))
    print("\n  seeds needed for a 95% CI half-width <= "
          f"{TARGET_HALF_WIDTH} points:", json.dumps(need, indent=2))
    if "final" not in state.done:
        state.done.append("final")
    state.save()
    return True


# =============================================================================
# rationale register
# =============================================================================

FIXED = {
    "benchmark": ("D", "Split-CIFAR-100, 20 tasks x 5 classes, class-incremental: the standard "
                       "benchmark, same as Stage 1"),
    "network": ("D", "reduced ResNet-18, nf=20 (Lopez-Paz & Ranzato 2017, GEM), same as Stage 1"),
    "max_modules": ("D", "no cap. Splits are per class, so there can be at most one learner per "
                         "class (100); the number of learners is a result, not a setting"),
    "class_order": ("D", "a different random class order for every seed, so no result depends "
                         "on one order"),
    "buffer": ("D", "check and replay are separate reservoirs, so check images are never replayed"),
    "hist_len": ("D", "= max(smooth, establish_checks): histories are only read through their "
                      "last `smooth` entries and their length, so any longer history gives "
                      "identical decisions"),
    "refresh_batch / refresh_neg": ("D", "a refresh step has the composition of a training step "
                                         "(batch_size own, neg foreign)"),
    "refresh lr": ("D", "the learner's own optimiser and lr"),
    "route_temp": ("D", "only used by the 'soft_oc' diagnostic router, not by the reported "
                        "'soft' router"),
    "signals": ("D", "all four signals multiplied (product of experts); each is also reported "
                     "alone"),
    "eval chunk": ("D", "evaluation batch size; BatchNorm is in eval mode, so results do not "
                        "depend on it"),
}


def write_register(state):
    lines = ["# Hyperparameter rationale (Stage 2d)\n",
             "Kinds: **D** derived, **T** tuned on validation, **I** insensitive (swept, "
             "default kept). Noise band = 2 SE of a difference, SD pooled over the block.\n",
             "| Setting | Value | Kind | Reason | Evidence |", "|---|---|---|---|---|"]
    for k, (kind, why) in FIXED.items():
        lines.append(f"| {k} | — | {kind} | {why} | — |")
    for k, r in state.rationale.items():
        ev = (f"grid {r['grid']} → means {r['means']}; band {r['noise_band']}; "
              f"seeds {r['seeds']}; arms {r['arms']}")
        why = r["reason"] + (f". {r['note']}" if r.get("note") else "")
        lines.append(f"| {k} | {r['value']} | {r['kind']} | {why} | {ev} |")
    (state.root / "rationale.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"register -> {state.root / 'rationale.md'}")


# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "stage2d"))
    ap.add_argument("--block", choices=BLOCK_NAMES + ["final"], action="append")
    ap.add_argument("--all", action="store_true", help="every block not yet done, in order, then final")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--tune-seeds", type=int, default=len(TUNE_SEEDS),
                    help="seeds per tuning setting (protocol: 2). More seeds narrow the noise "
                         "band; a block re-run with more seeds reuses the runs it already has")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    if args.smoke:
        root = root.parent / (root.name + "_smoke")
    state = State(root)

    if args.list:
        for b in BLOCKS:
            mark = "done" if b["name"] in state.done else "    "
            print(f"[{mark}] {b['name']:<14} {b['param'] or 'router'}: {b['grid']}  arms {b['arms']}")
        print(f"[{'done' if 'final' in state.done else '    '}] final")
        return

    todo = args.block or []
    if args.all:
        todo = [n for n in BLOCK_NAMES if n not in state.done] + ["final"]
    if not todo:
        raise SystemExit("nothing to do: use --block NAME, --all or --list")
    for name in todo:
        # a block may only run once every block before it is frozen
        prior = BLOCK_NAMES[:BLOCK_NAMES.index(name)] if name in BLOCK_NAMES else BLOCK_NAMES
        missing = [p for p in prior if p not in state.done]
        if missing:
            raise SystemExit(f"block '{name}' needs these frozen first: {missing}")
        ok = run_final(state, args) if name == "final" else run_block(
            state, next(b for b in BLOCKS if b["name"] == name), args)
        write_register(state)
        if not ok:
            raise SystemExit(f"block '{name}' had failed runs; fix and re-run (finished runs are kept)")


if __name__ == "__main__":
    main()
