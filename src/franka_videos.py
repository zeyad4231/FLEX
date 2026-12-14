"""FR3 demo videos, replayed from the LLM cache (0 API calls; an uncached prompt raises).

  video 1  fr3_rq2_sequence.mp4   3 s intro: one stage-1 path at 0/20/45 deg max cup tilt; then
                                  seed 2, FLEX vs FLEX+V through the 5 RQ2 stages
                                  (stages 1-4 at double speed, stage 5 at normal speed)
  video 2  fr3_transfer.mp4       new scene 1006, top-down: seed 3 ("metal") vs seed 1 ("electronic")

The arm replays the candidate each method's learned reward picks (joint angles interpolated
between the 21 waypoints) with a cup in the gripper that tilts with the hand.

Usage:
  python src/franka_videos.py              # both videos -> docs/videos/
  python src/franka_videos.py --preview    # one PNG still per video, to check the layout
"""
import argparse
import json
import textwrap
import os
from pathlib import Path

os.environ.setdefault("FLEX_MODEL", "gpt-4o")  # the cache was built with gpt-4o

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import numpy as np
import pybullet as p

import franka_env as E
import franka_irl as F
import llm
import rq2_franka as R
import rq2_franka_transfer as TR
from baselines import METHODS
from flex import names
from irl import learn_theta, make_mask_verifier, normalized_reward, plan, sample_demos

OUT = Path(__file__).resolve().parent.parent / "docs" / "videos"
FPS = 20
W, H = 1280, 720
VIEW_W, VIEW_H = 620, 400
plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
INK, MUTED, GOOD, BAD = "#1f2328", "#57606a", "#1a7f37", "#cf222e"
FONT = 11


def _no_api():
    raise RuntimeError("uncached prompt: the videos must replay from cache/ only")


llm._client_get = _no_api


# ------------------------------------------------------------------ capture
def capture(seed, method):
    """Re-run rq2_franka's sequence for one (seed, method); keep what the video shows."""
    layout, trajs, _, keep = E.load_candidates(seed)
    stages = []
    for k in range(len(R.STAGES)):
        env, tr = E.stage_env(layout, k), trajs[keep[k]]
        stages.append((env, tr, F.true_rewards(env, tr)))
    task = lambda: F.compiled([F.ORIENTATION], *stages[0][:2])[0]
    features, history, out = [task()], [], []
    for k, st in enumerate(R.STAGES):
        env, tr, true_r = stages[k]
        demos = sample_demos(true_r, seed=seed)
        features, log = METHODS[method](features, env, tr[:5], R.INSTRUCTION, list(history),
                                        st["correction"], verifier=make_mask_verifier(R.feature_column, env, tr, demos))
        log = list(log)
        if not any(R.measures_cup(f, env, tr) for f in features):  # same rule as rq2_franka.py
            features = [task()] + features
            log.append(("RULE", "cup orientation restored"))
        history.append(st["correction"])
        Phi = np.stack([R.feature_column(f, env, tr) for f in features], axis=1)
        theta, X = learn_theta(Phi, demos)
        idx = plan(X, theta)
        dead = [f["name"] for f in features if R.feature_column(f, env, tr).std() < 1e-9]
        out.append({"objects": layout["stages"][k], "correction": st["correction"], "features": names(features),
                    "dead": dead, "log": log, "traj": tr[idx], "r_hat": normalized_reward(true_r, idx)})
    return out


def capture_transfer(scene_seed, runs):
    """[(label, R_hat, trajectory)] for each (seed, method) run, on one new scene."""
    scene = TR.load_scene(scene_seed)
    rows = json.loads(Path("results/rq2_franka.json").read_text())
    out = []
    for seed, method, label in runs:
        r = next(x for x in rows if x["seed"] == seed and x["method"] == method)
        layout, trajs, _, keep = E.load_candidates(seed)
        env, tr = E.stage_env(layout, 4), trajs[keep[4]]
        train = (env, tr, F.true_rewards(env, tr))
        feats = F.compiled([{"name": n, "code": c} for n, c in r["code"].items()], env, tr)
        idx = TR.choose(feats, TR.fit_stage5(feats, train, seed), scene)
        out.append({"label": label, "features": [f["name"] for f in feats],
                    "r_hat": normalized_reward(scene[2], idx), "traj": scene[1][idx]})
    objects = {o["type"]: o["pos"] for o in _objects(scene[0])}
    return objects, out


def _objects(env):
    i = 1
    while f"objects{i} type" in env:
        yield {"type": env[f"objects{i} type"], "pos": env[f"objects{i} pos"][0]}
        i += 1


# ------------------------------------------------------------------ PyBullet scene + cup
class Stage:
    """One PyBullet scene with the FR3, a cup in the gripper, and a camera."""

    def __init__(self, objects, camera):
        self.robot, _ = E.build_scene(objects)
        self.arm = E._arm(self.robot)[0]
        self.tcp = E._link(self.robot, "fr3_hand_tcp")
        for j in range(p.getNumJoints(self.robot)):  # fingers closed on the cup (radius 0.035)
            if b"finger" in p.getJointInfo(self.robot, j)[1]:
                p.resetJointState(self.robot, j, 0.035)
        cup = p.createVisualShape(p.GEOM_CYLINDER, radius=0.035, length=0.09, rgbaColor=(0.80, 0.33, 0.18, 1))  # terracotta: stands out from the white arm
        coffee = p.createVisualShape(p.GEOM_CYLINDER, radius=0.031, length=0.004, rgbaColor=(0.30, 0.17, 0.08, 1))
        self.cup = p.createMultiBody(0, -1, cup)
        self.coffee = p.createMultiBody(0, -1, coffee)
        self.view, self.proj = camera

    def pose(self, q):
        for j, v in zip(self.arm, q):
            p.resetJointState(self.robot, j, float(v))
        pos, orn = p.getLinkState(self.robot, self.tcp, computeForwardKinematics=True)[4:6]
        down = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)[:, 2]  # TCP z: down when upright
        p.resetBasePositionAndOrientation(self.cup, pos, orn)
        p.resetBasePositionAndOrientation(self.coffee, list(np.add(pos, -0.043 * down)), orn)  # liquid on top
        return np.array(pos)

    def image(self):
        _, _, rgba, _, _ = p.getCameraImage(VIEW_W, VIEW_H, self.view, self.proj, shadow=1,
                                            lightDirection=[1, -1, 2], renderer=p.ER_TINY_RENDERER)
        return np.reshape(rgba, (VIEW_H, VIEW_W, 4))[:, :, :3].astype(np.uint8)

    def to_px(self, xyz):
        """World points (n, 3) -> pixel coordinates (n, 2) of this camera."""
        V = np.array(self.view).reshape(4, 4).T
        P = np.array(self.proj).reshape(4, 4).T
        c = (P @ V @ np.c_[xyz, np.ones(len(xyz))].T).T
        ndc = c[:, :3] / c[:, 3:4]
        return np.c_[(ndc[:, 0] + 1) / 2 * VIEW_W, (1 - ndc[:, 1]) / 2 * VIEW_H]


def oblique():
    """From in front of the robot, slightly above: start on the left, goal on the right."""
    view = p.computeViewMatrix([1.45, 0.0, 1.00], [0.42, 0.0, 0.15], [0, 0, 1])
    return view, p.computeProjectionMatrixFOV(45, VIEW_W / VIEW_H, 0.05, 5)


def top_down():
    view = p.computeViewMatrix([0.48, 0.0, 1.55], [0.48, 0.0, 0.0], [1, 0, 0])  # robot base at the bottom
    return view, p.computeProjectionMatrixFOV(45, VIEW_W / VIEW_H, 0.05, 5)


def frames_of(traj, n):
    """n joint configurations along a trajectory (linear in joint space between waypoints)."""
    q = traj[:, E.Q]
    s = np.linspace(0, len(q) - 1, n)
    i = np.minimum(s.astype(int), len(q) - 2)
    return q[i] + (s - i)[:, None] * (q[i + 1] - q[i])


# ------------------------------------------------------------------ drawing
def figure():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor("white")
    axes = [fig.add_axes([0.02 + 0.495 * i, 0.30, 0.47, 0.47 * W / H * VIEW_H / VIEW_W]) for i in range(2)]
    for ax in axes:
        ax.axis("off")
    return fig, axes


def rings(ax, sc, objects, ee, upto, bad=lambda name, props: "electronic" in props):
    """MARGIN circle around each object on the table; red once the gripper has entered the
    margin of an object the user wants avoided (ground truth: electronic)."""
    for name, pos in objects.items():
        circle = sc.to_px(np.array([[pos[0] + E.MARGIN * np.cos(a), pos[1] + E.MARGIN * np.sin(a), pos[2] + 0.005]
                                    for a in np.linspace(0, 2 * np.pi, 60)]))
        near = upto > 1 and np.linalg.norm(ee[:upto, :2] - np.array(pos[:2]), axis=1).min() < E.MARGIN
        hit = near and bad(name, E.PROPERTIES[name])
        ax.plot(circle[:, 0], circle[:, 1], color=BAD if hit else "#8c959f", lw=2.5 if hit else 1,
                ls="-" if hit else "--")
        c = sc.to_px(np.array([[pos[0], pos[1], pos[2] + 0.02]]))[0]
        ax.text(c[0], c[1] - 16, name, ha="center", fontsize=10, color=INK, weight="bold")


def short(name, n=44):
    return name if len(name) <= n else name[:n - 1] + "…"


def op_lines(st):
    """The stage's edits worth showing, with colour: refusals green, constant features red."""
    lines = []
    for step, msg in st["log"]:
        if msg.startswith(("no change", "no new feature", "intent")) or step == "ADD" and "already" in msg:
            continue
        col = GOOD if "refused" in msg else MUTED
        for w in textwrap.wrap(f"[{step}] {msg}", 78)[:2]:
            lines.append((w, col))
    for d in st["dead"]:
        lines.append((f"'{short(d, 36)}' is constant here: matches no object", BAD))
    return lines[-4:]


# ------------------------------------------------------------------ video 1
SPEED = [2, 2, 2, 2, 1]  # stages 1-4 at double speed
TITLE, MOVE, HOLD = 1.5, 4.0, 2.5  # seconds at normal speed
HOLD_LAST = 5.0
INTRO, INTRO_MOVE = 3.0, 2.4  # tilt intro: the same path at 0/20/45 deg max tilt


def tilt_triple(seed):
    """Stage-1 candidates (0, 20, 45 deg) that share one path; candidates() makes the tilt
    variants of a path consecutively. Picks the triple whose 45 deg lean is most sideways
    (along y), so the oblique camera (looking along -x) sees it best."""
    layout, trajs, tilts, keep = E.load_candidates(seed)
    tr, tl = trajs[keep[0]], tilts[keep[0]]
    ee = tr[:, :, E.EE_XYZ]
    trip = [i for i in range(len(tr) - 2) if tl[i] == 0 and np.allclose(tl[i + 1:i + 3], E.TILTS[1:])
            and np.abs(ee[i + 1:i + 3] - ee[i]).max() < 2e-3]
    assert trip, "no path with all three tilt variants"
    i = max(trip, key=lambda i: abs(tr[i + 2, E.T // 2, 84]))  # TCP z-axis, y component (state 79:88)
    return layout["stages"][0], tr[i:i + 3]


def tilt_deg(sc):
    """Current cup tilt from vertical, in degrees."""
    orn = p.getBasePositionAndOrientation(sc.cup)[1]
    return np.degrees(np.arccos(np.clip(-np.array(p.getMatrixFromQuaternion(orn))[8], -1, 1)))


def video_sequence(seed, path_out, preview=False):
    runs = {m: capture(seed, m) for m in ("FLEX", "FLEX+V")}
    assert llm.usage["api_calls"] == 0
    fig, axes = figure()
    intro_axes = [fig.add_axes([0.015 + 0.33 * i, 0.30, 0.31, 0.31 * W / H * VIEW_H / VIEW_W]) for i in range(3)]
    for ax in intro_axes:
        ax.axis("off")
    intro_objects, intro_trajs = tilt_triple(seed)
    n_intro, n_intro_move = int(INTRO * FPS), int(INTRO_MOVE * FPS)
    texts = []

    def clear():
        for t in texts:
            t.remove()
        texts.clear()
        for ax in axes + intro_axes:
            for a in list(ax.lines) + list(ax.images) + list(ax.patches) + list(ax.texts):
                a.remove()

    def put(x, y, s, **kw):
        texts.append(fig.text(x, y, s, **{"fontsize": FONT, "color": INK, **kw}))

    def draw_intro(i):
        for ax in axes:
            ax.set_visible(False)
        put(0.5, 0.955, "The candidates the robot chooses from", ha="center", fontsize=13, weight="bold")
        put(0.5, 0.905, "every path comes in 3 variants: max cup tilt 0°, 20° or 45° (0° at start and goal)   ·   "
            "the true reward wants the cup upright", ha="center", fontsize=12, color="#0969da")
        if "intro" not in scenes:
            scenes.clear()
            scenes["intro"] = Stage(intro_objects, oblique())
        sc = scenes["intro"]
        j = min(i, n_intro_move - 1)
        for ax, tr, tmax in zip(intro_axes, intro_trajs, (0, 20, 45)):
            sc.pose(frames_of(tr, n_intro_move)[j])
            ax.imshow(sc.image())
            ax.set_xlim(0, VIEW_W), ax.set_ylim(VIEW_H, 0)
            x0 = ax.get_position().x0
            put(x0, 0.70, f"max tilt {tmax}°", fontsize=13, weight="bold", color=GOOD if tmax == 0 else BAD)
            put(x0 + 0.31, 0.70, f"now {tilt_deg(sc):.0f}°", ha="right", fontsize=13)

    plan_ = [("intro", "intro", i) for i in range(n_intro)]  # (stage, phase, t in [0,1])
    for k in range(5):
        sp = SPEED[k]
        plan_ += [(k, "title", 0)] * int(TITLE * FPS / sp)
        n = int(MOVE * FPS / sp)
        plan_ += [(k, "move", i / (n - 1)) for i in range(n)]
        plan_ += [(k, "hold", 1)] * int((HOLD_LAST if k == 4 else HOLD) * FPS / sp)
    scenes, cache = {}, {}

    def draw(i):
        k, phase, t = plan_[i]
        clear()
        if phase == "intro":
            return draw_intro(t)
        for ax in axes:
            ax.set_visible(True)
        put(0.5, 0.955, f"FLEX vs FLEX+V on a simulated Franka FR3   ·   seed {seed}   ·   instruction: "
            f"\"{R.INSTRUCTION}\"", ha="center", fontsize=13, weight="bold")
        put(0.5, 0.905, f"Stage {k + 1} of 5   ·   correction: \"{R.STAGES[k]['correction']}\""
            + ("   (×2 speed)" if SPEED[k] == 2 else ""), ha="center", fontsize=13, color="#0969da")
        for s in range(5):  # progress strip
            put(0.12 + 0.19 * s, 0.035, E.STAGE_LABELS[s], ha="center", fontsize=10,
                color="#0969da" if s == k else MUTED, weight="bold" if s == k else "normal")
        if k not in scenes:
            scenes.clear()
            scenes[k] = Stage(runs["FLEX"][k]["objects"], oblique())
        sc = scenes[k]
        for col, (ax, m) in enumerate(zip(axes, ("FLEX", "FLEX+V"))):
            st = runs[m][k]
            n = int(MOVE * FPS / SPEED[k])
            qs = frames_of(st["traj"], n)
            j = 0 if phase == "title" else round(t * (n - 1))
            key = (k, m, j)
            if key not in cache:
                cache.clear() if len(cache) > 400 else None
                sc.pose(qs[j])
                cache[key] = sc.image()
            ax.imshow(cache[key])
            upto = 1 if phase == "title" else max(2, int(t * 20) + 1)
            ee = st["traj"][:, E.EE_XYZ]
            rings(ax, sc, st["objects"], ee, upto)
            if upto > 1:  # on the table plane: the margin is measured in xy
                trail = sc.to_px(np.c_[ee[:, :2], np.zeros(len(ee))])[:upto]
                ax.plot(trail[:, 0], trail[:, 1], color="#0969da", lw=2, alpha=0.8)
            ax.set_xlim(0, VIEW_W), ax.set_ylim(VIEW_H, 0)
            x0 = 0.02 + 0.495 * col
            r = st["r_hat"]
            put(x0, 0.845, m, fontsize=13, weight="bold")
            if phase != "title":
                put(x0 + 0.47, 0.845, f"R̂ = {r:.2f}", ha="right", fontsize=13, weight="bold",
                    color=GOOD if r > 0.95 else BAD)
            put(x0, 0.255, "features: " + " · ".join(short(f, 40) for f in st["features"]), fontsize=10.5)
            for li, (line, c) in enumerate(op_lines(st)):
                put(x0, 0.215 - 0.036 * li, line, fontsize=10, color=c)
        put(0.5, 0.075, "R̂: normalized reward of the picked path (1 = best)   ·   blue: gripper path on the table   ·   "
            "dashed: 0.15 m margin, red once the gripper enters an electronic object's   ·   the cup tilts with the hand",
            ha="center", fontsize=9, color=MUTED)

    if preview:
        draw(next(i for i, (k, ph, t) in enumerate(plan_) if k == 4 and ph == "move" and t > 0.5))
        fig.savefig(path_out.with_suffix(".png"))
        return
    _save(fig, draw, len(plan_), path_out)


# ------------------------------------------------------------------ video 2
def video_transfer(scene_seed, path_out, preview=False):
    objects, runs = capture_transfer(scene_seed, [(3, "FLEX", "seed 3 learned \"metal\""),
                                                  (1, "FLEX", "seed 1 learned \"electronic\"")])
    assert llm.usage["api_calls"] == 0
    sc = Stage({n: tuple(v) for n, v in objects.items()}, top_down())
    fig, axes = figure()
    n = int(5.0 * FPS)
    plan_ = [0] * int(2.0 * FPS) + list(range(n)) + [n - 1] * int(4.0 * FPS)
    imgs = {}
    texts = []

    def put(x, y, s, **kw):
        texts.append(fig.text(x, y, s, **{"fontsize": FONT, "color": INK, **kw}))

    def draw(i):
        for t in texts:
            t.remove()
        texts.clear()
        for ax in axes:
            for a in list(ax.lines) + list(ax.images) + list(ax.patches) + list(ax.texts):
                a.remove()
        j = plan_[i]
        put(0.5, 0.955, f"Transfer to a new scene (no new demos): what concept did FLEX learn?",
            ha="center", fontsize=13, weight="bold")
        put(0.5, 0.905, "tablet: plastic, electronic   ·   fork: metal, utensil   ·   bowl: wooden   ·   "
            "ground truth: avoid electronics, keep the cup upright", ha="center", fontsize=11.5, color="#0969da")
        for col, (ax, run) in enumerate(zip(axes, runs)):
            qs = frames_of(run["traj"], n)
            if (col, j) not in imgs:
                sc.pose(qs[j])
                imgs[(col, j)] = sc.image()
            ax.imshow(imgs[(col, j)])
            ee = run["traj"][:, E.EE_XYZ]
            upto = max(2, int(j / (n - 1) * 20) + 1) if i >= 2 * FPS else 1
            trail = sc.to_px(np.c_[ee[:, :2], np.zeros(len(ee))])[:upto]
            ax.plot(trail[:, 0], trail[:, 1], color="#0969da", lw=2.5)
            rings(ax, sc, objects, ee, upto)
            ax.set_xlim(0, VIEW_W), ax.set_ylim(VIEW_H, 0)
            x0 = 0.02 + 0.495 * col
            put(x0, 0.845, run["label"], fontsize=13, weight="bold")
            if i >= 2 * FPS:
                put(x0 + 0.47, 0.845, f"R̂ = {run['r_hat']:.2f}", ha="right", fontsize=13, weight="bold",
                    color=GOOD if run["r_hat"] > 0.95 else BAD)
            feats = [f for f in run["features"] if "orientation" not in f]
            put(x0, 0.255, "features: cup orientation · " + " · ".join(feats), fontsize=10.5)
            put(x0, 0.215, "on the 5 training stages: R̂ = 1.00 (laptop and phone are both metal and electronic)",
                fontsize=10, color=MUTED)
        put(0.5, 0.075, "top-down view, robot base at the bottom   ·   dashed circles: 0.15 m margin   ·   "
            "red: the gripper entered an electronic object's margin", ha="center", fontsize=9, color=MUTED)

    if preview:
        draw(len(plan_) - 1)
        fig.savefig(path_out.with_suffix(".png"))
        return
    _save(fig, draw, len(plan_), path_out)


def _save(fig, draw, n_frames, path_out):
    anim = animation.FuncAnimation(fig, draw, frames=n_frames)
    anim.save(path_out, writer=animation.FFMpegWriter(
        fps=FPS, bitrate=3000, codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast", "-movflags", "+faststart"]))
    print(f"saved {path_out} ({n_frames / FPS:.1f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only", choices=["sequence", "transfer"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    p.connect(p.DIRECT)
    if a.only != "transfer":
        video_sequence(2, OUT / "fr3_rq2_sequence.mp4", a.preview)
    if a.only != "sequence":
        video_transfer(1006, OUT / "fr3_transfer.mp4", a.preview)
    llm.print_usage()
