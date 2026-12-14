"""FR3 CoffeeRobot: hand-written features, ground truth, and the IRL checkpoint (no API calls).

Features use the Franka signature f(environment, trajs, robot_env) -> (K, 1) and are compiled
through flex.compile_feature, the same sandbox GPT's code goes through.
The IRL code is irl.py's, unchanged: it works on any feature matrix over a finite candidate set.

Checkpoint: demos sampled from the ground truth (Boltzmann, irl.sample_demos); theta learned with
the right features must give R_hat ~ 1 on every stage and seed; wrong features must drop clearly.

Usage:
  python src/franka_irl.py      # prints the checkpoint table (needs cache/franka/, else ~15 min)
"""
import numpy as np
import pybullet as p

import franka_env as E
from flex import compile_feature
from irl import learn_theta, normalized_reward, plan, sample_demos

ROBOT_ENV = None  # shortcut: robot_env unused by our features; define it with the appendix's inputs


def distance_feature(prop):
    """Sum over waypoints of the end-effector xy distance to objects with `prop`, capped at MARGIN,
    averaged over those objects (same form as the 2D feature). Higher = stayed farther away."""
    slug = prop.replace(" ", "_")
    code = f'''
def distance_to_{slug}(environment, trajs, robot_env=None):
    positions = get_objects_with_property("{prop}", environment)
    if not positions:
        return np.zeros((len(trajs), 1))
    ee_xy = np.asarray(trajs)[:, :, {E.EE_XY.start}:{E.EE_XY.stop}]
    total = np.zeros(len(trajs))
    for pos in positions:
        d = np.linalg.norm(ee_xy - np.asarray(pos[:2]), axis=2)
        total += np.minimum(d, {E.MARGIN}).sum(axis=1)
    return (total / len(positions)).reshape(-1, 1)
'''
    return {"name": f"distance to {prop}", "code": code}


ORIENTATION = {"name": "cup orientation", "code": f'''
def cup_orientation(environment, trajs, robot_env=None):
    # cos(cup tilt) per waypoint = -(z-component of the TCP z-axis); 1 = upright. Summed over waypoints.
    return (-np.asarray(trajs)[:, :, {E.EE_ROT.start + 8}]).sum(axis=1).reshape(-1, 1)
'''}

# Ground truth: keep away from every electronic device and keep the cup upright.
# No goal/progress term: every candidate starts at the start and ends at the goal.
GROUND_TRUTH = [distance_feature("electronic"), ORIENTATION]
# Weights balance the two terms: std across candidates ~0.17 (electronic) vs ~1.23 (cup), ratio ~7.
THETA_STAR = np.array([7.0, 1.0])
BETA, N_DEMOS = 5.0, 5  # irl.sample_demos defaults, as in 2D


def compiled(features, env, trajs):
    return [{**f, "fn": compile_feature(f["code"], env, trajs[:5], ROBOT_ENV)} for f in features]


def feature_matrix(features, env, trajs):
    """Phi (K, n_features) for the Franka signature."""
    return np.hstack([f["fn"](env, trajs, ROBOT_ENV) for f in compiled(features, env, trajs)])


def true_rewards(env, trajs):
    return feature_matrix(GROUND_TRUTH, env, trajs) @ THETA_STAR


def r_hat(features, env, trajs, true_r, seed):
    """Demos from the ground truth -> theta (MaxEnt IRL) -> robot's trajectory -> normalized reward."""
    theta, X = learn_theta(feature_matrix(features, env, trajs), sample_demos(true_r, N_DEMOS, BETA, seed))
    return normalized_reward(true_r, plan(X, theta))


FEATURE_SETS = {
    "right: electronic + cup": GROUND_TRUTH,
    "wrong: bowl + cup": [distance_feature("bowl"), ORIENTATION],
    "wrong: laptop + cup": [distance_feature("laptop"), ORIENTATION],
}

def appendix_examples_check(env, trajs):
    """Run the two appendix examples (as they stand in prompts.py) through the sandbox.
    Returns (corr of the distance example on 'electronic' with our feature, corr of the
    orientation example with our cup feature)."""
    import prompts as P
    assert f"margin={E.MARGIN}" in P.EXAMPLE_DISTANCE_FRANKA, "prompt margin != franka_env.MARGIN"
    assert f"{E.EE_XY.start}:{E.EE_XY.stop}" in P.FUNCTION_INPUTS_FRANKA, "prompt EE indices != franka_env.EE_XY"
    code = lambda text: text.split("'''")[1]  # the examples are quoted with ''' in the appendix
    dist, ori = code(P.EXAMPLE_DISTANCE_FRANKA), code(P.EXAMPLE_ORIENTATION_FRANKA)
    book = compile_feature(dist, env, trajs, ROBOT_ENV)(env, trajs, ROBOT_ENV)
    assert book.shape == (len(trajs), 1) and not book.any(), "no book in the scene: expected zeros"
    elec = compile_feature(dist.replace('"book"', '"electronic"'), env, trajs, ROBOT_ENV)(env, trajs, ROBOT_ENV)
    o = compile_feature(ori, env, trajs, ROBOT_ENV)(env, trajs, ROBOT_ENV)
    gt = feature_matrix(GROUND_TRUTH, env, trajs)
    return np.corrcoef(elec[:, 0], gt[:, 0])[0, 1], np.corrcoef(o[:, 0], gt[:, 1])[0, 1]


if __name__ == "__main__":
    p.connect(p.DIRECT)
    for seed in range(5):
        layout, trajs, _, keep = E.load_candidates(seed)
        c_dist, c_ori = appendix_examples_check(E.stage_env(layout, 3), trajs[keep[3]])
        print(f"appendix examples, seed {seed} S4: distance('electronic') vs ours corr {c_dist:+.3f} | "
              f"orientation example vs our cup feature corr {c_ori:+.3f}")
        assert c_dist < -0.999, "distance example should be our feature with the sign flipped"
        assert c_ori < -0.999, "orientation example should be T - our cup feature"
    table = {name: np.zeros((5, 5)) for name in FEATURE_SETS}  # [seed, stage]
    demo_r = np.zeros((5, 5))
    for seed in range(5):
        layout, trajs, tilts, keep = E.load_candidates(seed)
        for k in range(5):
            env, tr = E.stage_env(layout, k), trajs[keep[k]]
            true_r = true_rewards(env, tr)
            demo_r[seed, k] = np.mean([normalized_reward(true_r, i)
                                       for i in sample_demos(true_r, N_DEMOS, BETA, seed)])
            for name, feats in FEATURE_SETS.items():
                table[name][seed, k] = r_hat(feats, env, tr, true_r, seed)
    p.disconnect()

    print(f"R_hat, mean over 5 seeds (min in brackets) | theta* = {THETA_STAR.tolist()}, beta = {BETA}, {N_DEMOS} demos")
    print(f"{'feature set':26s}" + "".join(f"{l:>20s}" for l in E.STAGE_LABELS))
    rows = {"demos themselves": demo_r, **table}
    for name, m in rows.items():
        print(f"{name:26s}" + "".join(f"{m[:, k].mean():>13.2f} ({m[:, k].min():.2f})" for k in range(5)))

    right = table["right: electronic + cup"]
    assert right.min() > 0.95, f"right features: R_hat min {right.min():.2f}"
    assert table["wrong: laptop + cup"][:, 4].mean() < right[:, 4].mean() - 0.1, "laptop-only does not drop in S5"
    assert table["wrong: bowl + cup"][:, 1:].mean() < right[:, 1:].mean() - 0.1, "bowl-only does not drop"
    print("checkpoint OK")
