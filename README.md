# Reproducing FLEX — Flexible Language-Guided Representation Editing

<p align="center">
  <a href="docs/videos/fr3_rq2_sequence.mp4"><img src="docs/videos/fr3_rq2_sequence.gif" width="640" alt="FLEX and FLEX+V on a simulated Franka arm: at stage 5 FLEX passes over the phone, FLEX+V goes around it"></a><br>
  <b>Five corrections on a simulated Franka arm:</b> at stage 5, FLEX passes over the phone; FLEX+V (ours) goes around it.
</p>

<p align="center">
  <a href="docs/videos/fr3_transfer.mp4"><img src="docs/videos/fr3_transfer.gif" width="640" alt="Two FLEX runs in a new scene: the one that learned metal passes over the tablet, the one that learned electronic avoids it"></a><br>
  <b>A new scene, no new demonstrations:</b> the run that learned <i>metal</i> passes over the tablet; the run that learned <i>electronic</i> avoids it.
</p>

<p align="center"><sub>Click a GIF for the full-quality video. Details: <a href="#fr3-extension-rq2-on-a-simulated-franka-arm">FR3 extension</a>.</sub></p>

A from-scratch reimplementation of **FLEX** ([Lee, Dennler, Sucholutsky & Bobu, arXiv:2610.28893](https://arxiv.org/abs/2610.28893)), a diagnosis of why a faithful reimplementation falls short of the paper's Table 1, and three changes that address the method's limitations.

📄 **Report (5 pages):** [`docs/FLEX_reproduction_report.pdf`](docs/FLEX_reproduction_report.pdf)  
🦾 **FR3 addendum (2 pages):** [`docs/addendum_fr3.pdf`](docs/addendum_fr3.pdf)  
📝 **Every implementation choice and observation:** [`DEVIATIONS.md`](DEVIATIONS.md)  
🎬 **2D demo videos:** [below](#demo-videos)

> The official repository ([MIT-CLEAR-Lab/FLEX](https://github.com/MIT-CLEAR-Lab/FLEX)) contained no code when this work was done (12 Nov 2026), so everything here is built from the paper and its appendix prompts.

---

## Key results

| | Result |
|---|---|
| **Reproduction (RQ1)** | Faithful FLEX averages **0.92** normalized reward vs. **0.99** in the paper |
| **Diagnosis** | MASK deletes the feature GENERALIZE has just created in **21 / 70** runs (prompt conflict, not a parsing or model issue) |
| **Change 1: demo-verified MASK** | RQ1 **0.92 → 0.98**; RQ2 correct features after **2** corrections instead of 5; zero extra LLM calls |
| **Transfer to new scenes** | FLEX + check **0.92** with 2.0 features vs. USF **0.78** with 7.0 features, supporting the paper's "compact, transferable" claim |
| **Change 2: language → θ** | "Stay further / you can get closer" corrections: **0.84 → 0.99** |
| **Change 3: feature memory** | Returning preference: **+3 points** with one demonstration, **−11 %** LLM calls |
| **[FR3 extension](#fr3-extension-rq2-on-a-simulated-franka-arm)** | RQ2 on a simulated 7-DoF Franka arm: FLEX scores **1.00** on all stages after **2** corrections, matching the paper, but drops at stage 5 in 1 of 5 seeds |

---

## Demo videos

The two FR3 videos are at the top of this page; these show the 2D work. Click a GIF for the full-quality video. Videos 1 and 2 replay the RQ2 run from the report (seed 0) using the cached GPT-4o answers, so they show the real decisions of the model, not a mock-up.

<p align="center">
  <a href="docs/videos/rq2_sequence.mp4"><img src="docs/videos/rq2_sequence.gif" width="640" alt="FLEX and FLEX+V side by side in the grid world through five corrections"></a><br>
  <b>1. Five corrections in a row (45 s):</b> FLEX vs. FLEX+V, with the path, operations and normalized reward after each one.
</p>

<p align="center">
  <a href="docs/videos/mask_failure.mp4"><img src="docs/videos/mask_failure.gif" width="640" alt="ADD, GENERALIZE and MASK step by step: MASK deletes the heat-source feature"></a><br>
  <b>2. Why FLEX loses the feature (31 s):</b> MASK deletes the heat-source feature; FLEX+V's demo check keeps it (LR = 39.3).
</p>

<p align="center">
  <a href="docs/videos/code_run.mp4"><img src="docs/videos/code_run.png" width="420" alt="The RQ2 script running in VS Code"></a><br>
  <b>3. The code running (56 s, click to play):</b> <code>rq2_grid.py</code> on seed 0 gives the same numbers as video 1, with 0 API calls.
</p>

Regenerate videos 1 and 2 with `python src/make_videos.py` (about 3 min, no API key needed; uses `ffmpeg`).

---

## How FLEX works (and what we added)

```mermaid
flowchart LR
    C["User correction<br/>'Don't burn yourself on the stove'"] --> A
    subgraph FLEX["FLEX: feature editing with GPT-4o"]
        A["ADD<br/>missing feature"] --> G["GENERALIZE<br/>stove → heat source"] --> M["MASK<br/>remove irrelevant"]
    end
    M --> F["Feature set Φ"]
    D["Demonstrations"] --> I["MaxEnt IRL<br/>learn weights θ"]
    F --> I --> P["Plan: best path<br/>argmax θᵀΦ(τ)"]
    D -. "Change 1: likelihood-ratio check<br/>refuses harmful removals" .-> M
    C -. "Change 2: 'how much' corrections<br/>scale θ directly" .-> I
    M -. "Change 3: archive instead of delete,<br/>reactivate later" .-> AR[("Feature memory")]
    AR -.-> A
```

The reward is linear in features, $R_\theta(\tau)=\theta^\top\Phi(\tau)$. Language decides **which** features Φ exist; demonstrations decide **how much** each matters (θ). Dotted arrows are our changes.

---

## Results

### RQ1: are all three operations necessary? (normalized reward, 1 = optimal)

| Method | Add | Gen | Mask | Add+Gen | Add+Mask | Mask+Gen | All three | **Avg** |
|---|---|---|---|---|---|---|---|---|
| *Paper:* FLEX | 1.00 | .91 | 1.00 | 1.00 | 1.00 | 1.00 | .99 | **.99** |
| *Paper:* ALGAE | 1.00 | .59 | .95 | .77 | .59 | .63 | .69 | .75 |
| *Paper:* MFE | .95 | .70 | 1.00 | .75 | .43 | .67 | .83 | .76 |
| *Paper:* USF | .64 | .72 | .90 | .80 | .99 | .78 | .78 | .80 |
| **Ours:** FLEX (faithful) | .97 | .93 | .95 | .92 | .96 | .90 | .81 | **.92** |
| **Ours:** ALGAE | .98 | .86 | 1.00 | .83 | .97 | .94 | .87 | .92 |
| **Ours:** MFE | .99 | .88 | .99 | .99 | .99 | 1.00 | .91 | .96 |
| **Ours:** USF | .99 | .94 | .99 | .99 | .99 | .94 | .94 | .97 |
| **Ours: FLEX + MASK check** | .99 | .99 | .99 | .98 | .99 | .98 | .93 | **.98** |
| **Ours: + GENERALIZE check** (current code) | .99 | .93 | 1.00 | .98 | .99 | .99 | .93 | .97 |

10 runs per cell (KitchenWorld + LavaLand × 5 seeds), GPT-4o (`gpt-4o-2024-08-06`, temperature 0).

### RQ2: a sequence of five corrections

<p align="center"><img src="docs/fig_rq2.png" width="620" alt="RQ2: mean normalized reward over all stages after each correction stage"></p>

Faithful FLEX reaches the right features only at stage 5, because MASK deletes *heat source* at stages 2 and 4. With the demo check, the right features hold from stage 2 onward.

### Transfer: does what was learned work in a new scene?

<p align="center"><img src="docs/fig_transfer.png" width="620" alt="Transfer test: same-scene vs new-scene normalized reward per method"></p>

In the scene where they learned, three methods tie at 0.97. Applied to new scenes without new demonstrations, compact and general feature sets transfer best.

### Change 2: corrections that say *how much*

| Correction (true change of the stove weight) | FLEX | **FLEX + θ** |
|---|---|---|
| "Stay much further away from the stove, even if you are farther from the fridge." (×3) | .79 | **1.00** |
| "Keep a bit more distance from the stove." (×2) | .86 | **.99** |
| "You can get closer to the stove, it's not that hot." (×0.3) | .81 | **.97** |
| "Getting a little closer to the stove is okay." (×0.5) | .89 | **1.00** |

False positives on ordinary corrections: **2 / 16** in realistic contexts, **0 / 5** when the related feature is already present.

### Change 3: feature memory when a preference returns

| | 1 demo | 2 demos | 5 demos | LLM calls |
|---|---|---|---|---|
| FLEX + check | .86 | .89 | .91 | 7.6 |
| **+ memory** | **.89** | **.91** | **.92** | **6.8** |

---

## FR3 extension: RQ2 on a simulated Franka arm

The paper's CoffeeRobot sequence (Sec. 5.2) on a simulated **Franka Research 3** in PyBullet. The arm carries a full cup over a table; the user's true preference is to avoid electronics (laptop, phone), and the bowl is a distractor. Same FLEX code as in 2D, with the paper's Franka prompts; 5 methods × 5 seeds, GPT-4o.

### Videos

Both are at the [top of this page](#reproducing-flex--flexible-language-guided-representation-editing) and replay the cached GPT-4o answers (0 API calls).

- [**Five corrections, seed 2**](docs/videos/fr3_rq2_sequence.mp4) (30 s): at stage 5, FLEX renames *electronic* to *lightweight electronic*, which matches no object, and passes over the phone. FLEX+V refuses the rename.
- [**Transfer to a new scene**](docs/videos/fr3_transfer.mp4) (11 s): FLEX, seed 3 vs. seed 1. The run that learned *metal* passes over the (plastic) tablet; the run that learned *electronic* avoids it.

### RQ2: five corrections, Figure 4 style

<p align="center"><img src="results/rq2_franka.png" width="900" alt="Normalized reward on each of the five stages, for the feature set after each correction stage, five methods"></p>

Each panel tests the feature set after stage *k* on one stage (mean ± SE, 5 seeds). As in the paper's Figure 4, FLEX scores 1.00 on every stage after two corrections. Two things differ:

- **Our FLEX drops at stage 5** (0.91–0.93 on stages 2–5), because of the seed-2 rename above. FLEX+V stays at 1.00.
- **Our baselines stay high** (final feature sets 0.96–1.00), while the paper's degrade. As in 2D, exact IRL with clean demonstrations can weight even a long feature list correctly in the scene where it was learned.

The paper averages three task variants (coffee, candle, bowling ball); we ran CoffeeRobot only.

### Transfer: did the method learn the right concept?

In the five stages every electronic object is also metal, so *electronic* and *metal* score the same. This test (ours, not in the paper) applies each learned reward, without new demonstrations, to 10 new scenes with a **tablet** (plastic, electronic), a **fork** (metal) and a bowl.

| Method | Features | Stage 5 | **New scenes** | Worst scene | Concept learned, seeds 0–4 |
|---|---|---|---|---|---|
| FLEX | 2.0 | .91 | .92 | .86 | electronic, electronic, other, metal, electronic |
| ALGAE | 4.0 | 1.00 | .85 | .64 | other ×5 |
| MFE | 5.4 | 1.00 | **.98** | .95 | electronic, electronic, other, electronic, other |
| USF | 7.0 | 1.00 | .88 | .81 | other ×5 |
| **FLEX+V** | 2.0 | 1.00 | .95 | .88 | electronic, electronic, electronic, metal, electronic |
| *Reference: electronic + cup* | | 1.00 | 1.00 | 1.00 | |
| *Reference: metal + cup* | | 1.00 | .76 | .42 | |
| *Reference: bowl + cup* | | .76 | .85 | .64 | |
| *Reference: cup only* | | .76 | .85 | .64 | |

*Features* is the average number in the final set, cup orientation included. *Worst scene* is the lowest of the 10 scenes, averaged over seeds. MFE transfers best by score. FLEX+V finds the single concept *electronic* most often (4 of 5 seeds); its whole loss comes from seed 3, which learned *metal*, a concept its demonstrations cannot tell apart from *electronic*. MFE and FLEX+V each lose points in one seed only, so with 5 seeds the gap between them is not conclusive.

### FR3 setup

On top of the [normal setup](#setup):

1. **PyBullet.** PyPI has no Windows wheel, so `pip` compiles it. First install the [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/) with the workload *Desktop development with C++*, then run `pip install -r requirements.txt`.
2. **Robot model.** Download Franka's robot description into `third_party/` (ignored by git):
   ```bash
   git clone --depth 1 https://github.com/frankaemika/franka_description third_party/franka_description
   ```
3. **Check the scene.** This builds the FR3 URDF and saves one camera image:
   ```bash
   python src/franka_scene.py --out results/test_scene.png
   ```

### FR3 commands

| Result | Command | Output | Approx. time |
|---|---|---|---|
| Candidate trajectories + checks | `python src/franka_env.py` | `cache/franka/` (ignored by git) | 3 min per seed, once |
| IRL checkpoint, hand-written features | `python src/franka_irl.py` | printed | < 1 min |
| RQ2, all 5 methods | `python src/rq2_franka.py` | `results/rq2_franka.json`, `.png` | < 1 min |
| Transfer test | `python src/rq2_franka_transfer.py` | `results/rq2_franka_transfer.json`, `_table.md` | < 1 min, plus about 3 min per scene the first time |
| Both videos | `python src/franka_videos.py` | `docs/videos/fr3_*.mp4` | about 10 min |

Times are with cached GPT-4o answers and, after the first row, cached trajectories. From an empty LLM cache, the RQ2 run costs about **$2.20** and takes about 20 min; the other commands never call the API. For a test run of the RQ2 or transfer command, add `--out results/test`.

All FR3 choices (layouts, margin, ground truth, prompt adaptations, new objects) are entries 20–30 in [`DEVIATIONS.md`](DEVIATIONS.md).

---

## Setup

Requires **Python 3.10+** and an OpenAI API key.

```bash
git clone https://github.com/zeyad4231/FLEX.git
cd FLEX
python -m venv .venv
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# macOS / Linux:          source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, `pybullet` needs a C++ compiler ([FR3 setup](#fr3-setup)). For the 2D experiments only, delete the `pybullet` line from `requirements.txt` first.

Create a file named `.env` in the project folder (it is ignored by git):

```
OPENAI_API_KEY=sk-...
FLEX_MODEL=gpt-4o
```

Without `FLEX_MODEL`, the code defaults to `gpt-4o-mini` (cheap, for debugging). All reported numbers use `gpt-4o`.

**Caching.** Every LLM answer is saved in `cache/` (keyed by model, prompt and temperature). Re-running an experiment whose answers are cached is free and gives identical results. Running all 2D experiments from an empty cache costs roughly **$7** with `gpt-4o`.

---

## Reproducing the results

Run all commands from the main project folder. Quick self-tests first (each file has a small demo at the bottom):

```bash
python src/llm.py         # one LLM call, then the same call again from the cache
python src/gridworld.py   # builds the 9×9 world and its 12,870 paths
python src/irl.py         # checkpoint: correct features give normalized reward ≈ 1 (no API calls)
python src/flex.py        # one FLEX update on the paper's "All three" scenario
```

Then the experiments:

| Result | Command | Output in `results/` | Approx. time |
|---|---|---|---|
| RQ1, paper's four methods | `python src/rq1.py` | `rq1.json`, `rq1_table.md` | 40 min |
| RQ1, FLEX + checks | `python src/rq1.py --methods FLEX+V --out results/rq1_flexV2` | `rq1_flexV2.json` | 5 min |
| Diagnosis of the over-masking | `python src/diagnose_rq1.py` | printed | < 1 min |
| RQ2, paper's four methods | `python src/rq2_grid.py` | `rq2_grid.json`, `rq2_grid.png` | 25 min |
| RQ2, FLEX + checks | `python src/rq2_grid.py --methods FLEX+V --out results/rq2_flexV` | `rq2_flexV.json` | 5 min |
| Transfer to new scenes | `python src/rq1_transfer.py` | `rq1_transfer.json`, `rq1_transfer_table.md` | 20 min |
| Change 3: feature memory | `python src/improvement1_memory.py --out results/improvement1_memory_v3` | `improvement1_memory_v3.json` | 2 min |
| Change 2: language → θ | `python src/improvement2_theta.py --out results/improvement2_theta_v2` | `improvement2_theta_v2.json` | 3 min |
| Demo videos 1 and 2 | `python src/make_videos.py` | `docs/videos/*.mp4` | 3 min |

Times are with cached answers on a laptop CPU; most time goes into evaluating features on all 12,870 paths. Useful flags for `rq1.py` and `rq2_grid.py`: `--methods`, `--seeds`, `--domains`, `--scenarios`, `--out`.

> For a quick test run, add `--out results/test`: without it, `rq1.py` and `rq2_grid.py` overwrite the full results in `results/`.

> `results/rq1_flexV.json` was produced by an earlier commit where only MASK was checked (row "FLEX + MASK check" above). The current code also checks GENERALIZE (row "+ GENERALIZE check").

---

## Project structure

```
FLEX/
├── src/                      all code (run scripts from the main folder: python src/<script>.py)
├── results/                  JSON results, tables and plots from every experiment
├── cache/                    every GPT answer (makes re-runs free and identical)
├── docs/                     report PDF, figures, Franka appendix prompts
│   └── videos/               the demo videos (three 2D, two FR3) and their GIFs
├── third_party/              Franka's robot description (not in git, see FR3 setup)
├── DEVIATIONS.md             all choices the paper leaves open, observations, changes
├── README.md
└── requirements.txt
```

| File in `src/` | What it does |
|---|---|
| `llm.py` | Every GPT call: caching, retries, token and cost tracking |
| `gridworld.py` | 9×9 KitchenWorld / LavaLand, object properties, all 12,870 corner-to-corner paths |
| `irl.py` | Features, ground truth, simulated demos (Eq. 2), MaxEnt IRL (Eq. 3), normalized reward, demo-likelihood check |
| `prompts.py` | The paper's appendix prompts, copied verbatim (adaptations marked `ADAPTED`) |
| `flex.py` | ADD / GENERALIZE / MASK, sandbox for LLM-written feature code, feature memory |
| `baselines.py` | ALGAE (add only), MFE, USF, and `FLEX+V` (FLEX + checks) |
| `theta_language.py` | Change 2: classifies "which" vs. "how much" corrections and scales θ |
| `rq1.py` | RQ1: 7 scenarios × 2 worlds × 5 seeds |
| `rq2_grid.py` | RQ2: the five-stage correction sequence in the grid world |
| `rq1_transfer.py` | Learned rewards applied to new scenes without new demonstrations |
| `improvement1_memory.py` | Change 3: returning-preference experiment |
| `improvement2_theta.py` | Change 2: "how much" experiment and false-positive check |
| `diagnose_rq1.py` | Finds the over-masking runs and checks every cached MASK answer |
| `make_videos.py` | Demo videos 1 and 2, replayed from the cache |
| `franka_scene.py` | FR3 URDF, table and objects in PyBullet, camera image |
| `franka_env.py` | FR3 stage layouts and candidate trajectories (IK, collision checks, cup tilts) |
| `franka_irl.py` | FR3 ground truth, hand-written features, IRL checkpoint |
| `rq2_franka.py` | RQ2 on the FR3: five-stage CoffeeRobot sequence |
| `rq2_franka_transfer.py` | FR3 transfer test: tablet, fork and bowl in 10 new scenes |
| `franka_videos.py` | The two FR3 videos, replayed from the cache |
| `fig_fr3_rq2.py` | Figure 1 of the FR3 addendum, from `results/rq2_franka.json` |

---

## Limitations of this reproduction

- The **user study** was not reproduced. The **7-DoF Franka** domain was run in simulation only, for one of the paper's three tasks (CoffeeRobot), with a finite set of candidate trajectories.
- The November report covers the 2D work only, so it still lists the Franka domain as not reproduced; the [addendum](docs/addendum_fr3.pdf) covers the FR3.
- ALGAE is approximated as FLEX with only the ADD operation.
- The paper does not specify ground-truth weights, demonstration noise, layouts or LavaLand's object properties; our choices are listed in `DEVIATIONS.md`.
- The demo check is only as good as the evidence in the current scene's demonstrations, and it tests features one at a time.
- 5 seeds per setting: the feature-memory gain is suggestive, not statistically significant.

## Reference

> A. Lee, N. Dennler, I. Sucholutsky, A. Bobu. *Flexible Language-Guided Representation Editing for Adaptive Robot Behavior.* arXiv:2610.28893, 2026.
