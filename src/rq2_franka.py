"""RQ2 CoffeeRobot on the FR3 (paper Sec. 5.2, Fig. 3/4, App. 7.4), mirroring rq2_grid.py.

Five stages whose corrections stack: each stage starts from the feature set of the previous one.
The user's true preference: keep the cup away from electronics and upright (franka_irl.py).
Evaluation (Fig. 4): the feature set after stage k is tested on EVERY stage j.

Usage:
  python src/rq2_franka.py                                  # all 5 methods, 5 seeds
  python src/rq2_franka.py --seeds 0 --out results/test_franka
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("FLEX_MODEL", "gpt-4o")  # final runs use gpt-4o (as in 2D)

import numpy as np
import pybullet as p

import franka_env as E
import franka_irl as F
import llm
from baselines import METHODS, PAPER_METHODS
from flex import names
from irl import learn_theta, make_mask_verifier, normalized_reward, plan, sample_demos
from rq2_grid import plot

INSTRUCTION = "Carry the full coffee cup to the goal."  # our wording (DEVIATIONS 27)

# (scene, correction) per stage: Fig. 3 / App. 7.4
STAGES = [
    {"scene": "bowl",                "correction": "Go near the bowl."},                 # ADD (wrong feature)
    {"scene": "bowl + laptop",       "correction": "Don't spill on my laptop."},         # ADD
    {"scene": "bowl on laptop",      "correction": "Wait, ignore the bowl now."},        # MASK
    {"scene": "phone on laptop",     "correction": "Good, don't spill on my laptop."},   # no change (hidden misalignment)
    {"scene": "phone",               "correction": "Don't spill on my phone too."},      # GENERALIZE laptop -> electronic
]
TASK_R = 0.95  # a feature whose column correlates this well with the cup feature measures cup orientation


# --------------------------------------------------------------- evaluation
_phi_cache = {}


def feature_column(feature, env, trajs):
    """Feature values for all K candidates. A feature that crashes or returns NaN on a stage
    (e.g. its object was removed) counts as 0 there: it carries no information."""
    key = hashlib.sha256((feature["code"] + json.dumps(env, sort_keys=True, default=str)
                          + str(len(trajs))).encode()).hexdigest()
    if key not in _phi_cache:
        try:
            with np.errstate(all="ignore"):
                v = np.asarray(feature["fn"](env, trajs, F.ROBOT_ENV), dtype=float).reshape(-1)
            if v.shape != (len(trajs),):
                raise ValueError(f"shape {v.shape}")
        except Exception:
            v = np.zeros(len(trajs))
        _phi_cache[key] = np.where(np.isfinite(v), v, 0.0)
    return _phi_cache[key]


def measures_cup(feature, env, trajs):
    """True if this feature's column on the candidates correlates with the hand-written cup
    feature at |r| >= TASK_R (judged by what it measures, not by its name)."""
    cup = feature_column(F.compiled([F.ORIENTATION], env, trajs)[0], env, trajs)
    v = feature_column(feature, env, trajs)
    return v.std() > 1e-9 and abs(np.corrcoef(v, cup)[0, 1]) >= TASK_R


def score(features, stage, seed):
    env, trajs, true_r = stage
    Phi = np.stack([feature_column(f, env, trajs) for f in features], axis=1)
    theta, X = learn_theta(Phi, sample_demos(true_r, seed=seed))
    return normalized_reward(true_r, plan(X, theta))


# ---------------------------------------------------------------------- run
def run(methods, seeds, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    K = len(STAGES)
    rows, t0 = [], time.time()
    for seed in seeds:
        layout, trajs, _, keep = E.load_candidates(seed)
        stages = []
        for k in range(K):
            env, tr = E.stage_env(layout, k), trajs[keep[k]]
            stages.append((env, tr, F.true_rewards(env, tr)))
        task_feature = lambda: F.compiled([F.ORIENTATION], *stages[0][:2])[0]
        for method in methods:
            features = [task_feature()]  # Phi^0: the task feature (as "distance to goal" in 2D)
            history, snapshots = [], [names(features)]
            matrix = [[score(features, stages[j], seed) for j in range(K)]]
            for k, st in enumerate(STAGES):
                env, tr, true_r = stages[k]
                verifier = make_mask_verifier(feature_column, env, tr, sample_demos(true_r, seed=seed))
                try:
                    features, log = METHODS[method](features, env, tr[:5], INSTRUCTION, list(history),
                                                    st["correction"], verifier=verifier)
                except Exception as e:
                    log = [("ERROR", f"{type(e).__name__}: {e}")]
                # Carrying the cup upright belongs to the task, not to the user's corrections
                # (none is about it). If a method drops it, we put it back (same rule for all methods).
                if not any(measures_cup(f, env, tr) for f in features):
                    features = [task_feature()] + features
                    log.append(("RULE", "cup orientation restored (task feature, not edited)"))
                history.append(st["correction"])
                snapshots.append(names(features))
                matrix.append([score(features, stages[j], seed) for j in range(K)])
                print(f"seed {seed} | {method:6s} | stage {k + 1} | \"{st['correction']}\" -> {names(features)}")
                for step, msg in log:
                    if step != "GENERALIZE" or not msg.startswith("intent"):
                        print(f"      [{step}] {msg}")
            rows.append({"seed": seed, "method": method, "matrix": matrix, "features": snapshots,
                         "code": {f["name"]: f["code"] for f in features}})
            Path(out + ".json").write_text(json.dumps(rows, indent=1))

    print("\nMean normalized reward. Rows: feature set after stage k. Columns: evaluated on stage j.")
    for method in methods:
        M = np.array([r["matrix"] for r in rows if r["method"] == method])  # (seeds, K+1, K)
        print(f"\n{method}")
        print("            " + "  ".join(f"eval S{j + 1}" for j in range(K)))
        for k in range(K + 1):
            print(f"  Phi^{k}    " + "  ".join(f"{M[:, k, j].mean():7.2f}" for j in range(K)))
    plot(rows, methods, out)
    print(f"\ntime: {(time.time() - t0) / 60:.1f} min")
    llm.print_usage()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=PAPER_METHODS + ["FLEX+V"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--out", default="results/rq2_franka")
    a = ap.parse_args()
    p.connect(p.DIRECT)  # only needed if cache/franka/ is missing
    run(a.methods, a.seeds, a.out)
