"""CoffeeRobot scene on a simulated Franka Research 3 (FR3) in PyBullet.

Builds the FR3 URDF from Franka's franka_description (xacro), puts it on a table
with the paper's three objects (laptop, phone, bowl) and saves one camera image.
Objects are plain shapes: for FLEX only their names and properties matter.

Setup (once):
  git clone --depth 1 https://github.com/frankaemika/franka_description third_party/franka_description

Usage:
  python src/franka_scene.py                    # -> docs/fr3_scene.png
  python src/franka_scene.py --out results/test_scene.png
"""
import argparse
from pathlib import Path

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parent.parent
DESC = ROOT / "third_party" / "franka_description"
URDF = ROOT / "third_party" / "fr3.urdf"  # generated; mesh paths are relative to the project root

# Object properties: verbatim from the paper's appendix (CoffeeRobot).
PROPERTIES = {
    "laptop": ["laptop", "rectangular", "metal", "electronic"],
    "phone": ["phone", "lightweight", "metal", "electronic"],
    "bowl": ["bowl", "wooden", "lightweight", "round", "dishware"],
    # Transfer test only (ours, DEVIATIONS 28): separate "metal" from "electronic".
    "fork": ["fork", "metal", "utensil"],
    "tablet": ["tablet", "plastic", "electronic"],
}
# Look only: (shape, size, RGBA). Box size = full extents in m; cylinder = (radius, height).
LOOK = {
    "laptop": ("box", (0.32, 0.22, 0.02), (0.35, 0.37, 0.40, 1)),
    "phone": ("box", (0.15, 0.07, 0.01), (0.08, 0.08, 0.10, 1)),
    "bowl": ("cylinder", (0.08, 0.05), (0.62, 0.40, 0.22, 1)),
    "fork": ("box", (0.18, 0.025, 0.01), (0.75, 0.75, 0.78, 1)),
    "tablet": ("box", (0.25, 0.17, 0.008), (0.95, 0.95, 0.95, 1)),
}
HOME = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]  # Franka's standard ready pose
TABLE_HALF = (0.6, 0.6, 0.025)  # table top is z = 0; robot base at the origin
TABLE_CENTER = (0.45, 0.0, -0.025)


def fr3_urdf():
    """Convert fr3.urdf.xacro -> third_party/fr3.urdf (once) and return its path."""
    if URDF.exists():
        return URDF
    if not DESC.exists():
        raise FileNotFoundError(f"{DESC} missing; see 'Setup' at the top of this file")
    import xacro
    import xacro.substitution_args as sa
    # pip xacro resolves $(find pkg) through ROS (ament_index); we have no ROS, so point it
    # at the clone. Forward slashes: xacro evaluates paths inside Python string literals.
    sa._eval_find = lambda pkg: DESC.as_posix()
    doc = xacro.process_file(str(DESC / "robots/fr3/fr3.urdf.xacro"),
                             mappings={"hand": "true", "include_self_collision_geometry": "false"})
    text = doc.toprettyxml(indent="  ").replace("package://franka_description/",
                                                "third_party/franka_description/")
    URDF.write_text(text, encoding="utf-8")
    return URDF


def _body(shape, size, rgba, pos, mass=0.0):
    if shape == "box":
        half = [s / 2 for s in size]
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        z = half[2]
    else:
        r, h = size
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=h, rgbaColor=rgba)
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=r, height=h)
        z = h / 2
    return p.createMultiBody(mass, col, vis, basePosition=[pos[0], pos[1], pos[2] + z])


def build_scene(objects):
    """objects: {name: (x, y) or (x, y, z)}; z = height of the object's bottom (0 = on the table,
    > 0 = resting on another object). Returns (robot_id, {name: body_id})."""
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    table = p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=TABLE_HALF),
                              p.createVisualShape(p.GEOM_BOX, halfExtents=TABLE_HALF,
                                                  rgbaColor=(0.82, 0.71, 0.55, 1)),
                              basePosition=TABLE_CENTER)
    p.setAdditionalSearchPath(str(ROOT))  # mesh paths in fr3.urdf are relative to the project root
    robot = p.loadURDF(str(fr3_urdf()), useFixedBase=True)
    arm = [j for j in range(p.getNumJoints(robot)) if p.getJointInfo(robot, j)[2] == p.JOINT_REVOLUTE]
    assert len(arm) == 7, f"expected 7 arm joints, got {len(arm)}"
    for j, q in zip(arm, HOME):
        p.resetJointState(robot, j, q)
    ids = {name: _body(*LOOK[name], (*pos, 0.0)[:3]) for name, pos in objects.items()}
    return robot, ids


def render(width=960, height=720):
    """Camera image of the current scene, as an (height, width, 3) uint8 array."""
    view = p.computeViewMatrix(cameraEyePosition=[1.55, -1.05, 0.95],
                               cameraTargetPosition=[0.4, 0.0, 0.2], cameraUpVector=[0, 0, 1])
    proj = p.computeProjectionMatrixFOV(fov=50, aspect=width / height, nearVal=0.05, farVal=5)
    _, _, rgba, _, _ = p.getCameraImage(width, height, view, proj, shadow=1,
                                        lightDirection=[1, -1, 2], renderer=p.ER_TINY_RENDERER)
    return np.reshape(rgba, (height, width, 4))[:, :, :3].astype(np.uint8)


def snapshot(path, width=960, height=720):
    import matplotlib.pyplot as plt
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(path, render(width, height))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "fr3_scene.png"))
    args = ap.parse_args()
    p.connect(p.DIRECT)  # headless; no GUI window needed
    robot, ids = build_scene({"bowl": (0.45, -0.28), "laptop": (0.58, 0.02), "phone": (0.42, 0.30)})
    print("robot joints:", p.getNumJoints(robot), "| objects:", list(ids))
    snapshot(args.out)
    print("saved", args.out)
    p.disconnect()
