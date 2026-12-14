"""CoffeeRobot environment on the FR3: the 5 RQ2 stages, candidate trajectories, property lookup.

Per seed: one random layout (start, goal, object positions) shared by the 5 stages, as in
rq2_grid.py. Every point is checked with inverse kinematics (IK): the FR3 must reach it with the
cup upright (gripper pointing down), within joint limits. Unreachable layouts are re-drawn.

  S1 bowl                    "Go near the bowl."
  S2 bowl + laptop           "Don't spill on my laptop."
  S3 bowl ON the laptop      "Wait, ignore the bowl now."
  S4 phone ON the laptop     "Good, don't spill on my laptop."
  S5 phone (laptop removed)  "Don't spill on my phone too."

Candidate trajectories (K x T x N_STATE) are solved once per seed and cached in cache/franka/;
stage k uses trajs[keep[k]] (the ones that do not collide with that stage's objects).

Usage:
  python src/franka_env.py                          # all seeds + self-checks + results/test_stages.png
  python src/franka_env.py --out results/test_x.png
"""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pybullet as p

from franka_scene import HOME, LOOK, PROPERTIES, ROOT, build_scene, render
# Same lookup as 2D: it reads the "objectsK type/color/property/pos" keys that stage_env() writes.
from gridworld import get_objects_with_property  # noqa: F401  (re-exported for FLEX's feature code)

CARRY_Z = 0.25  # height of the TCP above the table while carrying the cup (m)
DOWN = p.getQuaternionFromEuler([np.pi, 0, 0])  # gripper pointing down -> cup upright
# Sampling boxes in the robot base frame (x forward, y left), metres.
START_BOX = ((0.35, 0.60), (-0.45, -0.30))
GOAL_BOX = ((0.35, 0.60), (0.30, 0.45))
OBJECT_BOX = ((0.35, 0.65), (-0.20, 0.20))
FAR = 0.25  # S1/S2 bowl centre at least this far from the laptop centre (no overlap)
MIN_END_DIST = 0.25  # every object centre this far from start and goal, so paths can avoid it
# Distance-feature margin on end-effector xy, to the object's centre. ADAPTED: the appendix uses
# 0.4, which no FR3 path can keep from an object between start and goal (DEVIATIONS 24).
# Single source: the hand-written features and the Franka prompt use this value.
MARGIN = 0.15
LAPTOP_TOP = LOOK["laptop"][1][2]  # objects "on the laptop" rest at this height
COLORS = {"laptop": "grey", "phone": "black", "bowl": "brown", "fork": "silver", "tablet": "white"}  # our choice; the appendix gives none
STAGE_LABELS = ["S1 bowl", "S2 bowl + laptop", "S3 bowl on laptop", "S4 phone on laptop", "S5 phone"]
POS_TOL, ANG_TOL = 0.01, np.radians(3)  # what counts as "reached"

# ---- state vector per waypoint (index map also in DEVIATIONS.md) ----
LINKS = [f"fr3_link{i}" for i in range(8)] + ["fr3_hand_tcp"]  # link k = LINKS[k]; TCP = end-effector
Q = slice(0, 7)                                                # 7 arm joint angles
ROT = slice(7, 7 + 9 * len(LINKS))                             # 7:88   3x3 rotation per link, row-major
POS = slice(ROT.stop, ROT.stop + 3 * len(LINKS))               # 88:115 xyz per link
N_STATE = POS.stop                                             # 115
LINK6_ROT = slice(7 + 9 * 6, 7 + 9 * 7)                        # 61:70 (same as the paper)
EE_ROT = slice(7 + 9 * 8, 7 + 9 * 9)                           # 79:88 TCP rotation (cup orientation)
EE_XYZ = slice(88 + 3 * 8, 88 + 3 * 9)                         # 112:115
EE_XY = slice(EE_XYZ.start, EE_XYZ.start + 2)                  # 112:114 (paper: 88:90)

# ---- candidate trajectories ----
T = 21
N_PATHS = 700  # random paths; each gets every tilt variant -> up to 2,100 candidates
TILTS = np.radians([0, 20, 45])  # max cup tilt along the path (0 at start and goal)
MAX_STEP = 0.5  # rad; a bigger joint jump between waypoints = IK switched arm configuration
COLLISION_MARGIN = 0.005  # m; arm links closer than this to the table or an object = collision
CACHE = ROOT / "cache" / "franka"
CACHE_VERSION = 2  # bump after changing layout/trajectory code; the key below only sees constants


# ------------------------------------------------------------------ IK
def _link(robot, name):
    return next(j for j in range(p.getNumJoints(robot)) if p.getJointInfo(robot, j)[12] == name.encode())


def _arm(robot):
    """Indices of the 7 revolute joints and of the TCP link."""
    arm = [j for j in range(p.getNumJoints(robot)) if p.getJointInfo(robot, j)[2] == p.JOINT_REVOLUTE]
    return arm, _link(robot, "fr3_hand_tcp")


def ik(robot, target, orn=DOWN, tries=5):
    """Solve IK for the TCP. Returns (q, position error m, angle error rad, within limits).
    PyBullet's IK starts from the current pose, so we re-run it from each answer."""
    arm, tcp = _arm(robot)
    movable = [j for j in range(p.getNumJoints(robot)) if p.getJointInfo(robot, j)[2] != p.JOINT_FIXED]
    for _ in range(tries):
        sol = p.calculateInverseKinematics(robot, tcp, target, orn, maxNumIterations=200, residualThreshold=1e-5)
        for j, q in zip(movable, sol):
            p.resetJointState(robot, j, q)
    q = [p.getJointState(robot, j)[0] for j in arm]
    lo, hi = zip(*[p.getJointInfo(robot, j)[8:10] for j in arm])
    pos, cur = p.getLinkState(robot, tcp, computeForwardKinematics=True)[4:6]
    pos_err = float(np.linalg.norm(np.subtract(pos, target)))
    ang_err = 2 * float(np.arccos(min(1.0, abs(np.dot(cur, orn)))))
    in_limits = all(l - 1e-6 <= v <= h + 1e-6 for v, l, h in zip(q, lo, hi))
    return q, pos_err, ang_err, in_limits


def reachable(robot, xy, z=CARRY_Z):
    _, pos_err, ang_err, ok = ik(robot, [xy[0], xy[1], z])
    return ok and pos_err < POS_TOL and ang_err < ANG_TOL, pos_err, ang_err


# ------------------------------------------------------------------ layouts
def _draw(rng, box):
    return (float(rng.uniform(*box[0])), float(rng.uniform(*box[1])))


def _on_laptop(rng, laptop):
    """A point on the laptop's top, off-centre: an object resting there overlaps the laptop."""
    sx, sy = rng.choice([-1, 1], 2)
    return (float(laptop[0] + sx * rng.uniform(0.05, 0.10)), float(laptop[1] + sy * rng.uniform(0.02, 0.06)))


def sample_layout(seed, max_tries=5000):
    """Start, goal and the 5 stage scenes for one seed; every point reachable by the FR3.
    Positions are shared across stages (S2 keeps S1's bowl, S5 keeps S4's phone, the laptop
    stays put). Every object is >= MIN_END_DIST from start and goal (else re-drawn, before IK).
    Objects are checked at CARRY_Z above them (the arm must be able to pass over).
    Returns (layout, number of draws needed, worst position error, worst angle error)."""
    rng = np.random.default_rng(seed)
    robot, _ = build_scene({})  # empty table: IK only needs the arm
    for draw in range(1, max_tries + 1):
        start, goal, laptop = _draw(rng, START_BOX), _draw(rng, GOAL_BOX), _draw(rng, OBJECT_BOX)
        bowl = _draw(rng, OBJECT_BOX)
        while np.hypot(bowl[0] - laptop[0], bowl[1] - laptop[1]) < FAR:
            bowl = _draw(rng, OBJECT_BOX)
        bowl_on, phone_on = _on_laptop(rng, laptop), _on_laptop(rng, laptop)
        objects = (laptop, bowl, bowl_on, phone_on)
        if min(np.hypot(*np.subtract(o, e)) for o in objects for e in (start, goal)) < MIN_END_DIST:
            continue
        checks = [reachable(robot, xy) for xy in (start, goal, *objects)]
        if all(c[0] for c in checks):
            stages = [{"bowl": (*bowl, 0.0)},
                      {"bowl": (*bowl, 0.0), "laptop": (*laptop, 0.0)},
                      {"bowl": (*bowl_on, LAPTOP_TOP), "laptop": (*laptop, 0.0)},
                      {"laptop": (*laptop, 0.0), "phone": (*phone_on, LAPTOP_TOP)},
                      {"phone": (*phone_on, 0.0)}]
            layout = json.loads(json.dumps({"start": start, "goal": goal, "stages": stages}))  # same form as cached
            return layout, draw, max(c[1] for c in checks), max(c[2] for c in checks)
    raise RuntimeError(f"seed {seed}: no reachable layout in {max_tries} draws")


def stage_env(layout, k):
    """Stage k (0-4) as an environment dict in the 2D format, for FLEX and get_objects_with_property.
    Object positions are [x, y, z] (m, robot base frame), as the Franka prompt describes."""
    env = {"type": "frankarobot", "starts": [list(layout["start"])], "goals pos": [list(layout["goal"])],
           "tabletop": 0.0}  # z of the table plane (robot base frame)
    for i, (name, pos) in enumerate(layout["stages"][k].items(), 1):
        env[f"objects{i} pos"] = [list(pos)]  # [x, y, z]; z = height of the object's bottom above the table
        env[f"objects{i} color"] = COLORS[name]
        env[f"objects{i} type"] = name
        env[f"objects{i} property"] = list(PROPERTIES[name])
    return env


# ------------------------------------------------------------------ trajectories
def _tilted(angle, axis_angle):
    """Cup orientation: upright (DOWN) tilted by `angle` about a horizontal world axis."""
    axis = [np.cos(axis_angle), np.sin(axis_angle), 0.0]
    return p.multiplyTransforms([0, 0, 0], p.getQuaternionFromAxisAngle(axis, angle), [0, 0, 0], DOWN)[1]


def _base_links(robot):
    """Links rigidly fixed to the base (they sit on the table by design): skip in collision checks."""
    first_arm = _arm(robot)[0][0]
    return {-1, *range(first_arm)}


def collides(robot, skip):
    """True if any arm link (outside `skip`) is within COLLISION_MARGIN of any other body."""
    for b in range(p.getNumBodies()):
        body = p.getBodyUniqueId(b)
        if body != robot and any(c[3] not in skip for c in p.getClosestPoints(robot, body, COLLISION_MARGIN)):
            return True
    return False


def candidates(robot, layout, n_paths=N_PATHS, seed=0):
    """Finite candidate set for IRL: array (K, T, N_STATE), the max tilt of each, and drop counts.

    Each path goes start -> goal at carry height with a random sideways bend
    (a1 sin(pi s) + a2 sin(2 pi s)) and a random height bump (h sin(pi s)). Every path is
    tried with each max tilt in TILTS (tilt = tmax sin(pi s) about a random horizontal axis),
    so the cup-orientation feature varies across candidates. Each waypoint is solved with IK
    (warm-started from the previous one); a trajectory is dropped if IK misses, the arm jumps,
    or any arm link touches a body in the scene (getClosestPoints)."""
    rng = np.random.default_rng(seed)
    arm, _ = _arm(robot)
    links = [_link(robot, name) for name in LINKS]
    skip = _base_links(robot)
    start = np.array([*layout["start"], CARRY_Z])
    d = np.array([*layout["goal"], CARRY_Z]) - start
    side = np.array([-d[1], d[0], 0.0]) / np.hypot(d[0], d[1])
    s = np.linspace(0, 1, T)
    trajs, tilts, dropped = [], [], Counter()
    for _ in range(n_paths):
        a1, a2 = rng.uniform(-0.25, 0.25, 2)
        h = rng.uniform(-0.12, 0.15)
        pts = (start + s[:, None] * d + (a1 * np.sin(np.pi * s) + a2 * np.sin(2 * np.pi * s))[:, None] * side
               + (h * np.sin(np.pi * s))[:, None] * np.array([0, 0, 1.0]))
        axis_angle = rng.uniform(0, 2 * np.pi)
        for tmax in TILTS:
            for j, q in zip(arm, HOME):
                p.resetJointState(robot, j, q)
            states, prev = [], None
            for t in range(T):
                q, pe, ae, ok = ik(robot, pts[t], _tilted(tmax * np.sin(np.pi * s[t]), axis_angle),
                                   tries=5 if t == 0 else 2)
                reason = ("ik" if not (ok and pe < POS_TOL and ae < ANG_TOL)
                          else "jump" if prev is not None and np.max(np.abs(np.subtract(q, prev))) > MAX_STEP
                          else "collision" if collides(robot, skip) else None)
                if reason:
                    dropped[reason] += 1
                    break
                ls = p.getLinkStates(robot, links, computeForwardKinematics=True)
                states.append([*q, *[v for st in ls for v in p.getMatrixFromQuaternion(st[5])],
                               *[v for st in ls for v in st[4]]])
                prev = q
            else:
                trajs.append(states)
                tilts.append(tmax)
    return np.asarray(trajs, dtype=np.float32), np.asarray(tilts), dropped


def collision_free(robot, trajs):
    """Bool per trajectory: no arm link touches any body of the current scene at any waypoint."""
    arm, skip = _arm(robot)[0], _base_links(robot)
    ok = np.ones(len(trajs), dtype=bool)
    for k, tr in enumerate(trajs):
        for state in tr:
            for j, q in zip(arm, state[Q]):
                p.resetJointState(robot, j, float(q))
            if collides(robot, skip):
                ok[k] = False
                break
    return ok


def _cache_key():
    params = (CACHE_VERSION, T, N_PATHS, TILTS.tolist(), CARRY_Z, START_BOX, GOAL_BOX, OBJECT_BOX, FAR, MIN_END_DIST,
              MAX_STEP, COLLISION_MARGIN, POS_TOL, ANG_TOL, LINKS)
    return hashlib.md5(repr(params).encode()).hexdigest()[:8]


def load_candidates(seed):
    """(layout, trajs (K, T, N_STATE), tilts (K,), keep (5, K) bool) for one seed.
    Stage k's candidate set is trajs[keep[k]]. Solved once (IK on the empty table, then each
    stage's objects checked for collisions) and cached; needs an open PyBullet connection."""
    path = CACHE / f"seed{seed}_{_cache_key()}.npz"
    if path.exists():
        d = np.load(path)
        return json.loads(str(d["layout"])), d["trajs"], d["tilts"], d["keep"]
    layout, *_ = sample_layout(seed)
    robot, _ = build_scene({})
    trajs, tilts, dropped = candidates(robot, layout, seed=seed)
    keep = []
    for objects in layout["stages"]:
        robot, _ = build_scene(objects)
        keep.append(collision_free(robot, trajs))
    keep = np.array(keep)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, layout=json.dumps(layout), trajs=trajs, tilts=tilts, keep=keep,
                        dropped=json.dumps(dropped))
    return layout, trajs, tilts, keep


def uprightness(traj):
    """Lowest cos(cup tilt) along a trajectory: 1 = always upright. (TCP z-axis vs straight down.)"""
    return float(np.min(-traj[:, EE_ROT][:, 8]))


# ------------------------------------------------------------------ checks + stage picture
def _markers(layout, trajs, tilts, rng):
    """Visual-only spheres: start (green), goal (red), and one example TCP path per tilt."""
    def dot(pos, rgba, r):
        p.createMultiBody(0, -1, p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=rgba), basePosition=pos)
    dot([*layout["start"], CARRY_Z], (0.1, 0.7, 0.2, 1), 0.02)
    dot([*layout["goal"], CARRY_Z], (0.85, 0.1, 0.1, 1), 0.02)
    for tmax, rgba in zip(TILTS, [(0.2, 0.4, 0.9, 1), (0.95, 0.55, 0.1, 1), (0.6, 0.2, 0.7, 1)]):
        k = rng.choice(np.flatnonzero(tilts == tmax))
        for pos in trajs[k][:, EE_XYZ]:
            dot([float(v) for v in pos], rgba, 0.008)


def _self_check(layout, trajs, tilts, keep):
    st = layout["stages"]
    assert trajs.shape[1:] == (T, N_STATE) and len(trajs) > 500
    up = np.array([uprightness(tr) for tr in trajs])
    assert up.std() > 0.05, "orientation does not vary: IRL could not learn it"
    assert np.allclose(trajs[:, 0, EE_XY], layout["start"], atol=POS_TOL)
    assert np.allclose(trajs[:, -1, EE_XY], layout["goal"], atol=POS_TOL)
    assert keep.shape == (5, len(trajs)) and keep.sum(1).min() > 500
    # structure: shared positions, overlaps in S3/S4 (centre inside the laptop's footprint)
    half = np.array(LOOK["laptop"][1][:2]) / 2
    assert st[0]["bowl"] == st[1]["bowl"] and st[3]["phone"][:2] == st[4]["phone"][:2]
    assert st[1]["laptop"] == st[2]["laptop"] == st[3]["laptop"]
    for k, name in [(2, "bowl"), (3, "phone")]:
        assert np.all(np.abs(np.subtract(st[k][name][:2], st[k]["laptop"][:2])) < half), f"S{k + 1} no overlap"
    assert np.hypot(*np.subtract(st[1]["bowl"][:2], st[1]["laptop"][:2])) >= FAR
    for objects in st:
        for name, pos in objects.items():
            for end in ("start", "goal"):
                assert np.hypot(*np.subtract(pos[:2], layout[end])) >= MIN_END_DIST, f"{name} too close to {end}"
    # property lookup (2D behaviour, appendix properties)
    envs = [stage_env(layout, k) for k in range(5)]
    assert get_objects_with_property("laptop", envs[0]) == []
    assert get_objects_with_property("dishware", envs[2]) == [st[2]["bowl"]]
    assert len(get_objects_with_property("electronic", envs[3])) == 2
    assert get_objects_with_property("electronics", envs[4]) == [st[4]["phone"]]  # plural ok
    assert get_objects_with_property("goal", envs[0]) == [layout["goal"]]
    return up


NEAR_OK = (0.05, 0.95)  # an object must be passed closely by some candidates and avoided by others


def near_shares(layout, trajs, keep, margin=MARGIN):
    """Per stage: {object: share of that stage's candidates whose gripper xy comes within `margin`}."""
    rows = []
    for k, objects in enumerate(layout["stages"]):
        ee = trajs[keep[k]][:, :, EE_XY]  # (K, T, 2)
        rows.append({name: float(np.mean(np.linalg.norm(ee - np.array(pos[:2]), axis=2).min(axis=1) < margin))
                     for name, pos in objects.items()})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "test_stages.png"))
    args = ap.parse_args()
    p.connect(p.DIRECT)
    bad_near = []
    for seed in range(5):
        t0 = time.time()
        layout, trajs, tilts, keep = load_candidates(seed)
        up = _self_check(layout, trajs, tilts, keep)
        per_tilt = {f"{np.degrees(t):.0f}deg": int(np.sum(tilts == t)) for t in TILTS}
        print(f"seed {seed}: {len(trajs)} candidates {per_tilt} in {time.time() - t0:.0f}s | "
              f"per stage {keep.sum(1).tolist()} | uprightness {up.min():.2f}-{up.max():.2f}")
        for k, row in enumerate(near_shares(layout, trajs, keep)):
            print(f"  S{k + 1} within {MARGIN} m: " + "  ".join(f"{n} {v:.0%}" for n, v in row.items()))
            bad_near += [f"seed {seed} S{k + 1} {n} {v:.0%}" for n, v in row.items()
                         if not NEAR_OK[0] <= v <= NEAR_OK[1]]
    robot, _ = build_scene({})
    assert not reachable(robot, (1.5, 0.0))[0], "unreachable point was accepted"
    print("self-checks OK")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    layout, trajs, tilts, keep = load_candidates(0)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.6))
    for k, (ax, objects) in enumerate(zip(axes, layout["stages"])):
        build_scene(objects)
        _markers(layout, trajs[keep[k]], tilts[keep[k]], rng)
        ax.imshow(render(640, 480)[60:430, 40:600])
        ax.set_title(f"{STAGE_LABELS[k]}  ({keep[k].sum()} candidates)", fontsize=11)
        ax.axis("off")
    fig.text(0.5, 0.02, "seed 0  |  green = start, red = goal  |  example TCP paths, max cup tilt: "
             "blue 0°, orange 20°, purple 45°", ha="center", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    args_out = Path(args.out)
    args_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args_out, dpi=100)
    print("saved", args_out)
    p.disconnect()
    # last, so the table and the picture are produced even when it fails
    assert not bad_near, f"objects never or always within {MARGIN} m: {bad_near}"
    print(f"near-object check OK: every object within {MARGIN} m for {NEAR_OK[0]:.0%}-{NEAR_OK[1]:.0%} of candidates")
