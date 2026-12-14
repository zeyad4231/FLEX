"""RQ2 transfer test on the FR3: does each method's final feature set carry the right CONCEPT?

In the five RQ2 stages every electronic object (laptop, phone) is also metal, so "avoid
electronics" and "avoid metal" score the same there. This test separates them (0 API calls):
for every (seed, method) in an rq2_franka results file, the final feature set Phi^5 (code from
the JSON) gets theta from that seed's stage-5 demos (as in rq2_franka.py), and the learned reward
is then used, WITHOUT new demos, in 10 new FR3 scenes with
  tablet (plastic, electronic)   fork (metal, utensil)   bowl (wooden, dishware)
Ground truth unchanged: avoid electronic (here: only the tablet) + keep the cup upright.

Concept per (seed, method): each non-task feature of Phi^5 (task = rq2_franka.measures_cup at stage 5) is regressed, in the new scenes, on
the capped distance to the tablet, the fork and the bowl; an object is "tracked" if its weight is
>= 25% of the largest one (R^2 >= 0.8, else the feature is "unclear"). Concept = electronic if the
tablet is tracked and the fork is not, metal if the fork and not the tablet, otherwise other.

Usage:
  python src/rq2_franka_transfer.py --results results/rq2_franka.json
  python src/rq2_franka_transfer.py --results results/test_franka.json --out results/test_franka_transfer
  python src/rq2_franka_transfer.py --refs-only --out results/test_transfer_refs   # references, seeds 0-4
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pybullet as p

import franka_env as E
import franka_irl as F
from irl import learn_theta, normalized_reward, plan, sample_demos
from rq2_franka import feature_column, measures_cup

TEST_SEEDS = list(range(1000, 1010))
OBJECTS = ("tablet", "fork", "bowl")
CONCEPT = {"tablet": "electronic", "fork": "metal", "bowl": "bowl"}
REFERENCE = {  # hand-written sanity rows: the test must separate these
    "ref: electronic + cup": F.GROUND_TRUTH,
    "ref: metal + cup": [F.distance_feature("metal"), F.ORIENTATION],
    "ref: bowl + cup": [F.distance_feature("bowl"), F.ORIENTATION],
    "ref: cup only": [F.ORIENTATION],
}


# ------------------------------------------------------------------ new scenes
NEAR_RANGE = (0.30, 0.80)  # tablet and fork: in the arm's way (share of candidates within MARGIN)
LATERAL = (0.0, 0.12)      # m off the start-goal line; tablet and fork on opposite sides
MIN_APART = 0.20           # m between object centres, so avoiding one is not avoiding another


def _ends(rng, robot):
    """Start and goal, both reachable (as franka_env.sample_layout)."""
    while True:
        start, goal = E._draw(rng, E.START_BOX), E._draw(rng, E.GOAL_BOX)
        if E.reachable(robot, start)[0] and E.reachable(robot, goal)[0]:
            return start, goal


def _near(ee, xy):
    return float(np.mean(np.linalg.norm(ee - np.asarray(xy), axis=2).min(axis=1) < E.MARGIN))


def place_objects(rng, robot, start, goal, ee, max_tries=20_000):
    """Tablet and fork across the start-goal line (opposite sides, different points along it),
    each within MARGIN for NEAR_RANGE of the candidates; bowl anywhere in OBJECT_BOX with
    E.NEAR_OK. All >= MIN_APART apart, >= E.MIN_END_DIST from start and goal, reachable.
    Placement uses only the candidates' geometry, never the rewards."""
    a, b = np.array(start), np.array(goal)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    for _ in range(max_tries):
        side = rng.choice([-1, 1])
        tablet = a + rng.uniform(0.3, 0.7) * (b - a) + side * rng.uniform(*LATERAL) * n
        fork = a + rng.uniform(0.3, 0.7) * (b - a) - side * rng.uniform(*LATERAL) * n
        bowl = np.array(E._draw(rng, E.OBJECT_BOX))
        objs = {"tablet": tablet, "fork": fork, "bowl": bowl}
        pts = list(objs.values())
        if min(np.linalg.norm(p_ - q) for i, p_ in enumerate(pts) for q in pts[i + 1:]) < MIN_APART:
            continue
        if min(np.linalg.norm(o - e) for o in pts for e in (a, b)) < E.MIN_END_DIST:
            continue
        shares = {k: _near(ee, v) for k, v in objs.items()}
        if not (all(NEAR_RANGE[0] <= shares[k] <= NEAR_RANGE[1] for k in ("tablet", "fork"))
                and E.NEAR_OK[0] <= shares["bowl"] <= E.NEAR_OK[1]):
            continue
        if all(E.reachable(robot, o)[0] for o in pts):
            return {k: (float(v[0]), float(v[1]), 0.0) for k, v in objs.items()}
    raise RuntimeError(f"no object placement in {max_tries} draws")


def load_scene(seed):
    """(env, trajs, true_r) for one new scene. Candidates are solved once on the empty table
    (~3 min), objects placed on them, colliding candidates dropped; cached."""
    path = E.CACHE / f"transfer{seed}_v2_{E._cache_key()}.npz"
    if path.exists():
        d = np.load(path)
        layout, trajs = json.loads(str(d["layout"])), d["trajs"]
    else:
        rng = np.random.default_rng(seed)
        robot, _ = E.build_scene({})
        start, goal = _ends(rng, robot)
        trajs, _, _ = E.candidates(robot, {"start": start, "goal": goal}, seed=seed)
        robot, _ = E.build_scene({})
        objects = place_objects(rng, robot, start, goal, trajs[:, :, E.EE_XY])
        layout = json.loads(json.dumps({"start": start, "goal": goal, "stages": [objects]}))
        robot, _ = E.build_scene(objects)
        trajs = trajs[E.collision_free(robot, trajs)]
        E.CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, layout=json.dumps(layout), trajs=trajs)
    env = E.stage_env(layout, 0)
    assert E.get_objects_with_property("electronic", env) == [list(layout["stages"][0]["tablet"])]
    assert E.get_objects_with_property("metal", env) == [list(layout["stages"][0]["fork"])]
    shares = E.near_shares(layout, trajs, np.ones((1, len(trajs)), bool))[0]
    print(f"new scene {seed}: {len(trajs)} candidates | within {E.MARGIN} m: "
          + "  ".join(f"{n} {v:.0%}" for n, v in shares.items()))
    return env, trajs, F.true_rewards(env, trajs)


# ------------------------------------------------------------------ evaluation
def fit_stage5(features, train, seed):
    """theta from the stage-5 demos; returns (theta, training mean, training std, in-scene R_hat)."""
    env, trajs, true_r = train
    Phi = np.stack([feature_column(f, env, trajs) for f in features], axis=1)
    theta, X = learn_theta(Phi, sample_demos(true_r, seed=seed))
    return theta, Phi.mean(0), Phi.std(0), normalized_reward(true_r, plan(X, theta))


def choose(features, fit, scene):
    """Index of the candidate the learned reward picks in a new scene (no new demos)."""
    theta, mu, sd, _ = fit
    env_t, trajs_t, _ = scene
    Phi_t = np.stack([feature_column(f, env_t, trajs_t) for f in features], axis=1)
    # a feature constant at stage 5 (e.g. its object is absent) got no weight; keep it at 0
    X_t = np.where(sd > 1e-9, (Phi_t - mu) / np.where(sd > 1e-9, sd, 1.0), 0.0)
    return int(np.argmax(X_t @ theta))


def transfer_scores(features, train, tests, seed):
    """theta from the stage-5 demos, then argmax of the learned reward in each new scene."""
    fit = fit_stage5(features, train, seed)
    return fit[3], [normalized_reward(s[2], choose(features, fit, s)) for s in tests]


def tracked_objects(feature, tests, refs):
    """Objects a feature responds to in the new scenes (see module docstring)."""
    ys, Xs = [], []
    for (env_t, trajs_t, _), R in zip(tests, refs):
        ys.append(feature_column(feature, env_t, trajs_t))
        Xs.append(R)
    y, X = np.concatenate(ys), np.vstack(Xs)
    if y.std() < 1e-9:
        return "constant"
    X = (X - X.mean(0)) / X.std(0)
    y = (y - y.mean()) / y.std()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    if 1 - np.mean((y - X @ beta) ** 2) < 0.8:
        return "unclear"
    w = np.abs(beta)
    return [o for o, b in zip(OBJECTS, w) if b >= 0.25 * w.max()]


def concept(tracked):
    objs = {o for t in tracked.values() if isinstance(t, list) for o in t}
    if "tablet" in objs and "fork" not in objs:
        return "electronic"
    if "fork" in objs and "tablet" not in objs:
        return "metal"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/rq2_franka.json")
    ap.add_argument("--out", default="results/rq2_franka_transfer")
    ap.add_argument("--refs-only", action="store_true", help="only the hand-written reference rows")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)), help="with --refs-only")
    a = ap.parse_args()
    p.connect(p.DIRECT)
    t0 = time.time()
    tests = [load_scene(s) for s in TEST_SEEDS]
    refs = [F.feature_matrix([F.distance_feature(o) for o in OBJECTS], env, tr) for env, tr, _ in tests]
    # sanity: the three concepts are not the same thing in the new scenes
    for o, c in zip(OBJECTS, np.corrcoef(np.vstack(refs).T)):
        print(f"  corr of distance to {o} with tablet/fork/bowl: " + " ".join(f"{x:+.2f}" for x in c))

    runs = [] if a.refs_only else json.loads(Path(a.results).read_text())
    rows, trains = [], {}
    for seed in a.seeds if a.refs_only else sorted({r["seed"] for r in runs}):
        layout, trajs, _, keep = E.load_candidates(seed)
        env, tr = E.stage_env(layout, 4), trajs[keep[4]]
        trains[seed] = (env, tr, F.true_rewards(env, tr))
        for name, feats in REFERENCE.items():
            ins, tr_s = transfer_scores(F.compiled(feats, env, tr), trains[seed], tests, seed)
            rows.append({"seed": seed, "method": name, "features": [f["name"] for f in feats],
                         "in_scene": ins, "transfer": tr_s, "tracked": {}, "concept": "-"})
    for r in runs:
        seed = r["seed"]
        env, tr, _ = trains[seed]
        feats = F.compiled([{"name": n, "code": c} for n, c in r["code"].items()], env, tr)
        ins, tr_s = transfer_scores(feats, trains[seed], tests, seed)
        tracked = {f["name"]: tracked_objects(f, tests, refs) for f in feats
                   if not measures_cup(f, env, tr)}
        rows.append({"seed": seed, "method": r["method"], "features": [f["name"] for f in feats],
                     "in_scene": ins, "transfer": tr_s, "tracked": tracked, "concept": concept(tracked)})
        print(f"seed {seed} | {r['method']:6s} | S5 {ins:.2f} | new scenes {np.mean(tr_s):.2f} | "
              f"{concept(tracked):10s} | {tracked}")
    Path(a.out + ".json").write_text(json.dumps(rows, indent=1))

    methods = list(dict.fromkeys(x["method"] for x in rows))
    seeds = sorted({x["seed"] for x in rows})
    if a.refs_only:  # per scene, to see where a reference falls short
        print("\n| Reference | in-scene S5 | " + " | ".join(f"{s}" for s in TEST_SEEDS) + " | mean | worst |")
        print("|---|---|" + "---|" * (len(TEST_SEEDS) + 2))
        for m in REFERENCE:
            T_ = np.array([x["transfer"] for x in rows if x["method"] == m])
            print(f"| {m} | {np.mean([x['in_scene'] for x in rows if x['method'] == m]):.2f} | "
                  + " | ".join(f"{v:.2f}" for v in T_.mean(0)) + f" | {T_.mean():.2f} | {T_.mean(0).min():.2f} |")
        return
    lines = ["| Method | in-scene S5 | new scenes | " + " | ".join(f"seed {s}" for s in seeds) + " |",
             "|---|---|---|" + "---|" * len(seeds)]
    for m in methods:
        rm = [x for x in rows if x["method"] == m]
        cell = {x["seed"]: x["concept"] for x in rm}
        lines.append(f"| {m} | {np.mean([x['in_scene'] for x in rm]):.2f} | "
                     f"{np.mean([np.mean(x['transfer']) for x in rm]):.2f} | "
                     + " | ".join(cell.get(s, "") for s in seeds) + " |")
    table = "\n".join(lines)
    Path(a.out + "_table.md").write_text(table + "\n")
    print("\n(mean normalized reward; seed columns = concept of the final feature set)\n" + table)
    print(f"\ntime: {(time.time() - t0) / 60:.1f} min (0 API calls)")


if __name__ == "__main__":
    main()
