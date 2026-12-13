"""CoffeeRobot environment on the FR3: per-seed layouts, checked for reachability.

A layout is a start and a goal for the cup (end-effector, TCP) plus table positions
for the objects. Every point is checked with inverse kinematics (IK): the FR3 must
reach it with the cup upright (gripper pointing down), within joint limits.
Unreachable layouts are re-drawn, so every seed is valid.

Usage:
  python src/franka_env.py          # check seeds 0-4, print the IK errors
"""
import time
from collections import Counter

import numpy as np
import pybullet as p

from franka_scene import HOME, PROPERTIES, build_scene

CARRY_Z = 0.25  # height of the TCP above the table while carrying the cup (m)
# Candidate trajectories: K x T x N. State per waypoint (our layout, not the paper's):
T = 21
Q, EE_XYZ, EE_ROT = slice(0, 7), slice(7, 10), slice(10, 19)  # joints, TCP xyz, TCP 3x3 rotation (row-major)
N_STATE = 19
N_PATHS = 700  # random paths; each gets every tilt variant -> up to 2,100 candidates
TILTS = np.radians([0, 20, 45])  # max cup tilt along the path (0 at start and goal)
MAX_STEP = 0.5  # rad; a bigger joint jump between waypoints = IK switched arm configuration
COLLISION_MARGIN = 0.005  # m; arm links closer than this to the table or an object = collision
DOWN = p.getQuaternionFromEuler([np.pi, 0, 0])  # gripper pointing down -> cup upright
# Sampling boxes in the robot base frame (x forward, y left), metres.
START_BOX = ((0.35, 0.60), (-0.45, -0.30))
GOAL_BOX = ((0.35, 0.60), (0.30, 0.45))
OBJECT_BOX = ((0.35, 0.65), (-0.20, 0.20))
POS_TOL, ANG_TOL = 0.01, np.radians(3)  # what counts as "reached"


def _arm(robot):
    """Indices of the 7 revolute joints and of the TCP link."""
    arm = [j for j in range(p.getNumJoints(robot)) if p.getJointInfo(robot, j)[2] == p.JOINT_REVOLUTE]
    tcp = next(j for j in range(p.getNumJoints(robot)) if p.getJointInfo(robot, j)[12] == b"fr3_hand_tcp")
    return arm, tcp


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


def _draw(rng, box):
    return (float(rng.uniform(*box[0])), float(rng.uniform(*box[1])))


def sample_layout(seed, max_tries=100):
    """Random start, goal and object positions for one seed, all reachable by the FR3.
    Objects are checked at CARRY_Z above them (the arm must be able to pass over them).
    Returns (layout dict, number of draws needed, worst position/angle error)."""
    rng = np.random.default_rng(seed)
    for draw in range(1, max_tries + 1):
        layout = {"start": _draw(rng, START_BOX), "goal": _draw(rng, GOAL_BOX)}
        layout.update({name: _draw(rng, OBJECT_BOX) for name in PROPERTIES})
        robot, _ = build_scene({})  # empty table: IK only needs the arm
        checks = [reachable(robot, xy) for xy in layout.values()]
        if all(c[0] for c in checks):
            return layout, draw, max(c[1] for c in checks), max(c[2] for c in checks)
    raise RuntimeError(f"seed {seed}: no reachable layout in {max_tries} draws")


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
    or any arm link touches the table or an object (getClosestPoints)."""
    rng = np.random.default_rng(seed)
    arm, tcp = _arm(robot)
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
                pos, orn = p.getLinkState(robot, tcp, computeForwardKinematics=True)[4:6]
                states.append([*q, *pos, *p.getMatrixFromQuaternion(orn)])
                prev = q
            else:
                trajs.append(states)
                tilts.append(tmax)
    return np.asarray(trajs, dtype=np.float32), np.asarray(tilts), dropped


def uprightness(traj):
    """Lowest cos(cup tilt) along a trajectory: 1 = always upright. (TCP z-axis vs straight down.)"""
    return float(np.min(-traj[:, EE_ROT][:, 8]))


if __name__ == "__main__":
    p.connect(p.DIRECT)
    for seed in range(5):
        layout, draws, pe, ae = sample_layout(seed)
        pts = "  ".join(f"{k} ({x:.2f},{y:.2f})" for k, (x, y) in layout.items())
        print(f"seed {seed}: draws {draws}, max IK error {pe * 1000:.2f} mm / {np.degrees(ae):.2f} deg | {pts}")

        robot, _ = build_scene({k: v for k, v in layout.items() if k in PROPERTIES})
        t0 = time.time()
        trajs, tilts, dropped = candidates(robot, layout, seed=seed)
        up = np.array([uprightness(tr) for tr in trajs])
        per_tilt = {f"{np.degrees(t):.0f}deg": int(np.sum(tilts == t)) for t in TILTS}
        print(f"  candidates {trajs.shape} in {time.time() - t0:.0f}s | kept per tilt {per_tilt} "
              f"| dropped {dict(dropped)} | uprightness {up.min():.2f}-{up.max():.2f}")
        # self-checks: shape, orientation feature not constant, endpoints right, no collisions kept
        assert trajs.shape[1:] == (T, N_STATE) and len(trajs) > 500
        assert up.std() > 0.05, "orientation does not vary: IRL could not learn it"
        assert np.allclose(trajs[:, 0, EE_XYZ][:, :2], layout["start"], atol=POS_TOL)
        assert np.allclose(trajs[:, -1, EE_XYZ][:, :2], layout["goal"], atol=POS_TOL)
        arm, skip = _arm(robot)[0], _base_links(robot)
        for k in np.random.default_rng(seed).choice(len(trajs), 20, replace=False):
            for state in trajs[k]:
                for j, q in zip(arm, state[Q]):
                    p.resetJointState(robot, j, float(q))
                assert not collides(robot, skip), f"kept trajectory {k} collides"
    # self-check: a point far outside the FR3's ~0.86 m reach must be rejected
    robot, _ = build_scene({})
    assert not reachable(robot, (1.5, 0.0))[0], "unreachable point was accepted"
    print("self-checks OK")
    p.disconnect()
