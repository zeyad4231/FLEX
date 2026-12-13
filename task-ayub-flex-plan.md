# Task: Prof. Ali Ayub (Concordia, PaInt Lab) — reproduce FLEX

**Due:** 19 Nov 2026 (confirmation email sent 12 Nov)
**Ask (his words, paraphrased):** reproduce the method in arXiv 2610.28893 (FLEX, Lee/Dennler/Sucholutsky/Bobu, MIT CLEAR Lab, CoRL 2026), suggest changes to address its limitations/assumptions, submit **Python code + short PDF** with results and an account of the experience with the code.

## Status (13 Dec) — FR3 extension in progress, due Sun 20 Dec
- **13 Dec:** Ayub: "Did you try this on the FR3 simulator also? Please share those videos as well." Reply drafted (Zeyad sends): not yet; setting up FR3 in PyBullet with CoffeeRobot, 5-correction sequence, FLEX + FLEX+V; results and videos **by Sun 20 Dec**.
- Build happens in Claude Code (desktop app) in the FLEX repo, guided by `FR3_PLAN.md` (reuse src/, verbatim Franka prompts, finite candidate trajectory set via IK, FR3 URDF from franka_description with Panda fallback, schedule 13–20 Dec).
- Official MIT-CLEAR-Lab/FLEX repo still had only README + LICENSE on 13 Dec.

## Earlier history
- **16 Nov:** sent report PDF (5 pages) + repo link github.com/zeyad4231/FLEX (public).
- **19 Nov:** Ayub asked for demo videos.
- **20 Nov:** sent 3 videos as attachments (also in repo `docs/videos/`): `rq2_sequence.mp4` (5 corrections, FLEX vs FLEX+V), `mask_failure.mp4` (stage 2: ADD none → GENERALIZE appliance→heat source → MASK deletes; FLEX+V refuses, LR = 39.3), `code_run.mp4` (Zeyad's VS Code recording). Videos 1–2 by `src/make_videos.py` from the cache.
- Gmail preview can't play the attachments but files are intact. Next time encode with `-movflags +faststart`.
- Lesson: running `rq2_grid.py` without `--out` overwrites results (README now warns).

## Key results (2D)
- **Reproduction RQ1 (70 runs/method):** faithful FLEX 0.92 vs paper 0.99. Baselines much stronger than paper (ALGAE .92, MFE .96, USF .97 vs .75/.76/.80).
- **Diagnosis:** MASK removes the feature GENERALIZE just created in 21/70 runs. Prompt conflict: MASK never sees the generalization intent.
- **RQ2 (5-stage):** end point matches paper; faithful FLEX correct only at stage 5.
- **Transfer (new scenes):** FLEX+V 0.92 (2.0 features), MFE .87, FLEX .86, USF .78 (7.0 features), ALGAE .77.
- **Change 1 — demo-verified MASK:** RQ1 .92 → .98; RQ2 correct from stage 2.
- **Change 2 — language → θ:** .84 → .99 on how-much corrections.
- **Change 3 — feature memory:** stage-3 R̂ .86/.89/.91 → .89/.91/.92 (1/2/5 demos), LLM calls 7.6 → 6.8.

## Not done in the Nov report
Franka 7-DoF PyBullet sequence (now in progress); user study.

## Paper limitations map (7 = 4 paper + 3 ours)
Paper: quasi-static rigid only; LLM common sense (partly via Change 1); ℓ ⊥ θ (Change 2); sim-only study. Ours: hand-written property tags; permanent MASK (Change 3); no verification of edits (Change 1).
