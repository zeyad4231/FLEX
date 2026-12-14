# FR3 extension — brief for Claude Code

## Status (handoff, 14 Dec 2026)

The plan's Sun–Wed steps are done (worked on 13–14 Dec). All on `main`, pushed to GitHub.

| Plan day | Done | Commits |
|---|---|---|
| Sun | PyBullet 3.2.7 built from source (no Windows wheel exists; VS 2022 C++ Build Tools installed). FR3 URDF from Franka's `franka_description` via pip `xacro` (cloned into `third_party/`, git-ignored; mesh paths project-relative). `src/franka_scene.py`: FR3 + table + laptop/phone/bowl, camera image. | `224758c`, `4c0c499` (newer report PDF moved into `docs/`) |
| Mon | `src/franka_env.py`: per-seed layouts shared by the 5 stages (S1 bowl · S2 + laptop · S3 bowl on laptop · S4 phone on laptop · S5 phone), every point IK-checked, objects ≥ 0.25 m from start and goal. Candidate trajectories (700 paths × tilts 0/20/45°, IK, joint-jump and collision filters via `getClosestPoints`) solved once per seed, kept per stage, cached in `cache/franka/` (git-ignored, ~45 MB, ~3 min per seed to rebuild). `get_objects_with_property` = the 2D function. | `a3e2eeb` |
| Tue | Franka appendix prompts in `src/prompts.py` (verbatim; matches `franka_appendix_prompts.txt` except the ADAPTED parts). `flex.compile_feature` accepts `f(environment, trajs, robot_env) -> (K, 1)`. `src/franka_irl.py`: hand-written features, ground truth, IRL checkpoint, and both appendix examples run through the sandbox. Orientation example fixed to link-6 `[2, 1]`. | `c05c3ea`, `2b4fde1` |
| Wed (part) | Franka prompts use the appendix environment layout (`objects: name: urdf / position / properties`, `tabletop`). `src/rq2_franka.py` (mirrors `rq2_grid.py`: FLEX, FLEX+V, Φᵏ × stage j matrix, Fig-4 plot). Dry run with a stub LLM: pipeline works end to end, 0 API calls. | `4dc9d0e` |

**Key numbers and choices**
- **State per waypoint, N = 115:** 0:7 joint angles · 7:88 rotation (3×3, row-major) of links fr3_link0…7 + fr3_hand_tcp, link k at 7+9k · 88:115 xyz per link, link k at 88+3k. **End-effector xy 112:114** (paper 88:90); **link-6 rotation 61:70** (same as paper); TCP rotation 79:88.
- **MARGIN = 0.15 m** (appendix 0.4 is unavoidable on the FR3: every object within 0.4 m of 100% of candidates). With 0.15 m each object is near for 54–89% of candidates in every stage and seed.
- **Ground truth:** R* = 7·Φ_electronic + 1·Φ_cup, **θ\* = (7, 1)** (balances the feature spreads 0.17 vs 1.23). Demos: Boltzmann β = 5, 5 demos. No goal term (every candidate ends at the goal).
- **Orientation fix:** the appendix example's `link6_rot[:, :, 2, 0]` does not track cup tilt on our FR3 (corr +0.43); `[2, 1]` (link-6 y-axis) equals cos(tilt) exactly. Prompt example ADAPTED to `[2, 1]`.
- **Candidates:** 1,355–1,521 per seed (~⅓ with 45° tilt); no candidate collides with an object.
- **IRL checkpoint** (`python src/franka_irl.py`, R̂ mean over 5 seeds, min in brackets):

  | feature set | S1 | S2 | S3 | S4 | S5 |
  |---|---|---|---|---|---|
  | demos themselves | 0.99 (0.96) | 1.00 (0.98) | 1.00 (0.98) | 1.00 (0.99) | 0.99 (0.96) |
  | right: electronic + cup | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |
  | wrong: bowl + cup | 1.00 (1.00) | 0.94 (0.69) | 0.99 (0.95) | 0.77 (0.55) | 0.76 (0.52) |
  | wrong: laptop + cup | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.76 (0.52) |

- **RQ2 setup:** instruction "Carry the full coffee cup to the goal."; Φ⁰ = [cup orientation] (task feature, restored if a method drops it, as the 2D goal feature).
- **DEVIATIONS.md 20–27:** 20 PyBullet build · 21 layouts + IK · 22 candidate trajectories · 23 state index map + stages · 24 MARGIN 0.15 + objects ≥ 0.25 m from start/goal · 25 ground truth θ\* · 26 appendix prompts + orientation `[2, 1]` · 27 RQ2 setup (env text, GENERALIZE prompt wording, instruction, Φ⁰). Continue at 28.

**Next (approved by Zeyad):** run seed 0 with gpt-4o, estimated **≈ $0.14, max ≈ $0.25** (60 calls, ~40k tokens in, ~3.5k out; FLEX and FLEX+V share cached prompts):

```powershell
.venv\Scripts\python src\rq2_franka.py --seeds 0 --out results/test_franka
```
Print the cost after (`llm.print_usage()` does it at the end). Then: compare with the paper's Figure 4, fix issues; all 5 seeds (≈ 5× the cost, confirm first) → `results/rq2_franka.json` + plot (Thu); PyBullet videos (Fri); 2-page addendum, README, DEVIATIONS (Sat); send to Prof. Ayub Sun 20 Dec.

**Open points:** `robot_env` is passed as `None` (objects never move). At 0.15 m, passing over the laptop's short edges or corners (0.16 / 0.19 m from its centre) counts as far. The cup itself and arm self-collision are not simulated. `franka_appendix_prompts.txt` is not committed.

---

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
