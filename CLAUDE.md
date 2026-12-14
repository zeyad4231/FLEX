# FLEX reproduction — working rules

Reproduction of FLEX (arXiv 2610.28893) in 2D (done) and its extension to a simulated Franka
Research 3 in PyBullet. **Current status and next step: [FR3_PLAN.md](FR3_PLAN.md), "Status" section.**

## How Zeyad wants to work
- **Step by step.** One step at a time; show results before moving on.
- **New files:** before Zeyad runs one, explain it briefly with a short flowchart.
- **Paid runs:** confirm the estimated API cost and wait for an OK before any run that calls the
  OpenAI API; print the cost after it (`llm.print_usage()`). Cached answers in `cache/` are free:
  keep the cache, it makes re-runs exact and free.
- **Test runs** always write to `--out results/test...`, so real results are never overwritten.
- **Never commit** `.env` or `results/test_*`.
- **DEVIATIONS.md:** log every choice the paper leaves open, and every ADAPTED change, continuing
  the numbering.
- **Prompts** in `src/prompts.py` are word for word from the paper's appendix; change only what is
  unavoidable, mark it `ADAPTED` in a comment, and log it in DEVIATIONS.md. The Franka source text
  is `docs/franka_appendix_prompts.txt`.

## Environment
- Windows, PowerShell, Python 3.12, venv in `.venv` (`.venv\Scripts\python src\<script>.py`).
- PyBullet is built from source (needs the VS 2022 C++ Build Tools; see DEVIATIONS 20).
- `third_party/franka_description` (git-ignored) is needed for the FR3 URDF; the clone command is
  at the top of `src/franka_scene.py`.
- FR3 candidate trajectories are cached in `cache/franka/` (git-ignored); `src/franka_env.py`
  rebuilds them (~3 min per seed) if missing.
