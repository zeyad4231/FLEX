# FR3 extension — brief for Claude Code

**Goal:** run the paper's RQ2 five-correction sequence (CoffeeRobot) on a simulated
Franka Research 3 (FR3) in PyBullet, for FLEX and FLEX+V, and make robot videos.
**Deadline:** send results + videos to Prof. Ali Ayub (Concordia) by **Sun 20 Dec 2026**.
Promised in the email: FR3 in PyBullet, CoffeeRobot, five-correction sequence, FLEX and FLEX+V.

## How I (Zeyad) want to work
- Step by step. Briefly explain each new file before I run it; flowcharts help.
- Confirm with me before any run that costs API money, and print the cost after it (llm.py already tracks it).
- Never commit `.env`. For test runs always pass `--out results/test...` so the real results are not overwritten.
- Log every choice the paper leaves open in `DEVIATIONS.md` (continue the numbering).
- Windows, PowerShell, Python 3.12, venv in `.venv`.

## Reuse, don't rewrite
The 2D code in `src/` is done and correct. Reuse it:
- `llm.py`: cached GPT-4o calls (keep the cache; it makes re-runs free).
- `prompts.py`: add the Franka appendix prompts **verbatim**, marked like the 2D ones (`ADAPTED` only where unavoidable).
- `flex.py`: ADD / GENERALIZE / MASK and the sandbox. Extend the sandbox for the Franka feature signature `f(environment, trajs, robot_env) -> (K, 1)`.
- `irl.py`: MaxEnt IRL, normalized reward, `make_mask_verifier` (FLEX+V). These work on any feature matrix over a finite trajectory set.
- `baselines.py`: FLEX and FLEX+V (ALGAE / MFE / USF are optional if time allows).
- `rq2_grid.py`: the five-stage structure, goal-restore rule and Figure-4 plot. Mirror it as `src/rq2_franka.py`.
- `make_videos.py`: same idea, but with frames from PyBullet's camera. Encode with `-movflags +faststart`.

## What the paper specifies (Section 5.2, Appendix 7.4, prompts in the appendix)
- **CoffeeRobot:** the arm carries a full coffee cup and must avoid electronic devices (laptop, phone); a wooden bowl is a distractor. Start configuration → goal configuration over a table.
- **Five stages and corrections:**
  1. Only a bowl: "Go near the bowl." → ADD bowl feature (wrong but expected).
  2. Bowl + laptop: "Don't spill on my laptop." → ADD laptop.
  3. Bowl overlaps laptop: "Wait, ignore the bowl now." → MASK bowl.
  4. Phone overlaps laptop: "Good, don't spill on my laptop." → no change needed (hidden misalignment).
  5. Laptop removed, phone only: "Don't spill on my phone too." → GENERALIZE laptop → electronic.
- **Ground truth:** avoid all electronics. In my ground-truth choice the cup should also stay upright (paper's orientation-feature example); record this as a deviation.
- **Object properties (appendix):** laptop: laptop, rectangular, metal, electronic. Phone: phone, lightweight, metal, electronic. Bowl: bowl, wooden, lightweight, round, dishware.
- **Trajectories:** K × T × N batches, T = 21 waypoints. The paper's state layout has the end-effector xy at indices 88:90 and the link-6 rotation at 61:70. Our layout will differ; the prompt text must then describe **our** indices (deviation).
- **Example features (appendix):** distance with a margin of 0.4 on end-effector xy; cup orientation from the link-6 rotation matrix.
- **Metric:** normalized reward over the candidate set, 5 seeds, Figure-4-style plot (Φk evaluated on each stage j).

## Open choices to decide (and log)
1. **Robot model.** FR3 URDF from Franka's `franka_description` (xacro → URDF with the `xacro` pip package). Fall back to PyBullet's bundled Panda only if that fails, and say so in the results.
2. **Candidate trajectory set.** The arm is continuous, so build a finite set: e.g. ~2,000 trajectories from random via-points around the straight start→goal line, solved with IK, plus orientation variants. IRL and R̂ then work exactly as in 2D.
3. **Demos.** Sampled from the ground-truth reward (Boltzmann, as in 2D); check β so that demos are informative.
4. **Objects.** Simple boxes/cylinders (URDF or `createMultiBody`) are fine; names and properties matter, not meshes.
5. **Seeds.** Randomize start, goal and object positions per seed, within reach of the arm.

## Suggested schedule
| Day | Work |
|---|---|
| Sun 13 Dec | Install PyBullet (check a Windows wheel for 3.12 exists; if not, Build Tools or a 3.11 venv). Load FR3 + table + objects, take one screenshot. |
| Mon 14 | `franka_env.py`: scenes per stage, state vector, candidate trajectories, `get_objects_with_property`. |
| Tue 15 | Franka prompts + sandbox; hand-written features; IRL checkpoint: correct features give R̂ ≈ 1 with no API calls. |
| Wed 16 | `rq2_franka.py`, one seed with gpt-4o (confirm cost first), FLEX and FLEX+V. |
| Thu 17 | All 5 seeds, Figure-4 plot, fix issues. |
| Fri 18 | Videos from PyBullet (FLEX vs FLEX+V, each stage). |
| Sat 19 | Short PDF addendum (2 pages), README section, DEVIATIONS. |
| Sun 20 | Send to Prof. Ayub. |

## Done means
- `python src/rq2_franka.py` reproduces the numbers from the cache with 0 API calls.
- `results/rq2_franka.json` and a plot; videos in `docs/videos/`; README + DEVIATIONS updated.
- Honest comparison with the paper's Figure 4, including anything that did not work.
