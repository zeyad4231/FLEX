"""FLEX: language-guided feature editing (paper Sec. 4).

A feature is a dict {"name": str, "code": str, "fn": callable(environment, trajectory)}.
flex_update() applies ADD -> GENERALIZE -> MASK to a feature list, given one
language correction. Each step logs what it did so experiments can be inspected.
"""
import json
import re
import sys
import types

import numpy as np

import llm
import prompts as P
from gridworld import get_objects_with_property, to_flat
from irl import make_distance_feature

# --------------------------------------------------------------- sandbox
# GPT's code does `from flexible_features.utils.env_utils import get_objects_with_property`
# (the paper's internal package). We register a fake module with that name so the
# import works and points to our own function.
_shim = types.ModuleType("flexible_features.utils.env_utils")
_shim.get_objects_with_property = get_objects_with_property
sys.modules.setdefault("flexible_features", types.ModuleType("flexible_features"))
sys.modules.setdefault("flexible_features.utils", types.ModuleType("flexible_features.utils"))
sys.modules["flexible_features.utils.env_utils"] = _shim


def compile_feature(code, env, test_traj, robot_env=None):
    """Run GPT's code, find its function, and test it.
    2D: test_traj is one trajectory, f(environment, trajectory) -> scalar.
    Franka: test_traj is a batch (K, T, N), f(environment, trajs, robot_env) -> (K, 1).
    Returns the function, or raises an error with a readable message."""
    namespace = {"np": np, "numpy": np, "get_objects_with_property": get_objects_with_property}
    exec(code, namespace)
    names = re.findall(r"^def\s+(\w+)\s*\(", code, flags=re.M)
    if not names:
        raise ValueError("no function definition found in the code")
    fn = namespace[names[-1]]
    if np.ndim(test_traj) == 3:
        value = np.asarray(fn(env, test_traj, robot_env), dtype=float)
        if value.shape != (len(test_traj), 1):
            raise ValueError(f"feature must return shape ({len(test_traj)}, 1), got {value.shape}")
    else:
        value = float(np.asarray(fn(env, to_flat(test_traj))).reshape(-1)[0])
    if not np.all(np.isfinite(value)):
        raise ValueError(f"feature returned a non-finite value: {value}")
    return fn


def _parse_code_answer(text):
    name = re.search(r'Feature name:\s*"?([^"\n]+)"?', text)
    code = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return (name.group(1).strip() if name else None), (code.group(1) if code else None)


def generate_feature_code(feature_name, env, test_traj, max_tries=3):
    """Ask GPT to write the code for `feature_name`; retry with the error message
    if the code crashes. Returns a feature dict."""
    if _franka(env):
        base = P.GENERATE_CODE_FRANKA.format(env=env_text(env), feature_name=feature_name)
    else:
        base = P.GENERATE_CODE_2D.format(env=env_text(env), feature_name=feature_name,
                                         example=P.EXAMPLE_DISTANCE_2D)
    prompt, error = base, None
    for _ in range(max_tries):
        answer = llm.chat(prompt, system=_system(env))
        _, code = _parse_code_answer(answer)
        try:
            if code is None:
                raise ValueError("no ```python code block found in the answer")
            fn = compile_feature(code, env, test_traj)
            return {"name": feature_name, "code": code, "fn": fn}
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            prompt = base + P.CODE_RETRY.format(error=error)
    raise RuntimeError(f"could not generate working code for '{feature_name}': {error}")


# --------------------------------------------------------------- helpers
def hand_feature(name, prop, r=3.0):
    """A hand-written starting feature (used for the initial, misaligned feature sets)."""
    return {"name": name, "code": f"make_distance_feature({prop!r}, r={r})",
            "fn": make_distance_feature(prop, r)}


def _franka(env):
    return env.get("type") == "frankarobot"


def _system(env):
    return P.SYSTEM_FRANKA if _franka(env) else P.SYSTEM_2D


def env_text(env):
    """Environment config as text: 2D in the style of Appendix 7.1; Franka in the appendix's
    'objects: name: urdf / position / properties' format plus the tabletop plane."""
    if _franka(env):
        lines = ["env:", "objects:"]
        for k in range(1, 4):
            if env.get(f"objects{k} pos"):
                name = env[f"objects{k} type"]
                lines += [f"    {name}:", f"        urdf: {name}.urdf",
                          f"        position: {[round(float(v), 3) for v in env[f'objects{k} pos'][0]]}",
                          f"        properties: {json.dumps(env[f'objects{k} property'])}"]
        lines.append(f"    tabletop: {env['tabletop']}")
        return "\n".join(lines)
    lines = ["env:"]
    for k, v in env.items():
        lines.append(f"{k}: {v!r}" if isinstance(v, str) else f"{k}: {v}")
    return "\n".join(lines)


def names(features):
    return [f["name"] for f in features]


def _same(a, b):
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    return norm(a) == norm(b)


# -------------------------------------------------------------------- ADD
def op_add(features, env, test_traj, instruction, history, correction, log, verifier=None, memory=None):
    prompt = P.ADD_GENERATE_FEATURE.format(env=env_text(env), instruction=instruction,
                                           history=history, correction=correction,
                                           features=names(features))
    answer = llm.chat(prompt, system=_system(env))
    if "NO NEW FEATURE" in answer.upper():
        log.append(("ADD", "no new feature"))
        return features
    first_line = next(l for l in answer.strip().splitlines() if l.strip())
    new_name = re.sub(r'^(feature( name)?:)?\s*["*`]*|["*`.]*$', "", first_line, flags=re.I).strip()
    if any(_same(new_name, n) for n in names(features)):
        log.append(("ADD", f"proposed '{new_name}' already exists -> skipped"))
        return features
    if memory:  # IMPROVEMENT 1: reuse an archived feature instead of writing new code
        old = _match_memory(new_name, memory, log)
        if old is not None:
            memory.remove(old)
            old["from_memory"] = True
            log.append(("MEMORY", f"reactivated '{old['name']}' (code + learned weight) for proposed '{new_name}'"))
            return features + [old]
    try:
        feat = generate_feature_code(new_name, env, test_traj)
    except RuntimeError as e:
        log.append(("ADD", f"code generation failed for '{new_name}' -> skipped ({e})"))
        return features
    log.append(("ADD", f"+ {new_name}"))
    return features + [feat]


# ------------------------------------------------------------- GENERALIZE
def op_generalize(features, env, test_traj, instruction, history, correction, log, verifier=None, memory=None):
    common = dict(env=env_text(env), instruction=instruction, history=history, correction=correction)
    intent = llm.chat(P.GEN_EXTRACT_INTENT.format(**common), system=_system(env)).strip()
    log.append(("GENERALIZE", f"intent: {intent}"))

    names_prompt = P.GEN_FEATURE_NAMES_FRANKA if _franka(env) else P.GEN_FEATURE_NAMES
    answer = llm.chat(names_prompt.format(intent=intent, features=names(features), **common),
                      system=_system(env))
    renames = {}
    for line in answer.splitlines():
        if "->" not in line:
            continue
        old, new = [s.strip().strip('"*`-').strip() for s in line.split("->", 1)]
        if "NO CHANGE" in new.upper() or _same(old, new):
            continue
        match = next((n for n in names(features) if _same(n, old)), None)
        if match:
            renames[match] = new

    out, seen = [], set()
    for f in features:
        old_name, new_name = f["name"], renames.get(f["name"])
        if new_name:
            try:
                g = generate_feature_code(new_name, env, test_traj)
                ok, drop = (True, 0.0)
                if verifier is not None and hasattr(verifier, "rename_ok"):  # improvement 3 guard
                    ok, drop = verifier.rename_ok(features, f, g)
                if ok:
                    for key in ("refers_to", "from_memory", "theta_raw"):  # keep memory through renames
                        if key in f:
                            g[key] = f[key]
                    f = g
                    log.append(("GENERALIZE", f"{old_name} -> {new_name}"))
                else:
                    log.append(("GEN-CHECK", f"refused '{old_name}' -> '{new_name}': demos fit worse (drop={drop:.1f})"))
            except RuntimeError as e:
                log.append(("GENERALIZE", f"code generation failed for '{new_name}' -> kept '{old_name}'"))
        key = re.sub(r"[^a-z0-9]", "", f["name"].lower())
        if key in seen:  # two features generalized to the same name -> keep one (DEVIATIONS.md)
            log.append(("GENERALIZE", f"merged duplicate '{f['name']}'"))
            continue
        seen.add(key)
        out.append(f)
    if not renames:
        log.append(("GENERALIZE", "no change"))
    return out


# -------------------------------------------------------------------- MASK
def op_mask(features, env, test_traj, instruction, history, correction, log, verifier=None, memory=None):
    keep = []
    for f in features:
        prompt = P.MASK_ELEMENT.format(env=env_text(env), instruction=instruction, history=history,
                                       correction=correction, features=names(features), feature=f["name"])
        answer = llm.chat(prompt, system=_system(env)).strip()
        digit = re.search(r"[01]", answer)
        relevant = digit is None or digit.group() == "1"  # unparseable -> keep (safe default)
        if not relevant and verifier is not None:  # IMPROVEMENT 3: demos must agree
            allowed, lr = verifier(features, f)
            if not allowed:
                log.append(("MASK-CHECK", f"refused removing '{f['name']}': demos depend on it (LR={lr:.1f})"))
                relevant = True
            else:
                log.append(("MASK-CHECK", f"allowed removing '{f['name']}' (LR={lr:.1f})"))
        if relevant:
            keep.append(f)
        else:
            log.append(("MASK", f"- {f['name']}"))
            if memory is not None:  # IMPROVEMENT 1: archive instead of forgetting
                f["refers_to"] = f.get("refers_to") or grounding(f, env)
                memory.append(f)
                log.append(("MEMORY", f"archived '{f['name']}' (measures: {', '.join(f['refers_to']) or '?'})"))
    if not keep:  # never return an empty feature set
        log.append(("MASK", "would remove everything -> kept original set"))
        return features
    if len(keep) == len(features):
        log.append(("MASK", "no change"))
    return keep


# ---------------------------------------------------------------- memory
MEMORY_MATCH = """A robot keeps an archive of features it used before. A new feature has been proposed:
proposed = "{proposed}"

Archived features:
{archive}

Does the proposed feature measure the same quantity as one of the archived features (same object or property, same kind of measurement)? Answer with ONLY the number of the matching archived feature, or NONE."""


def grounding(feature, env, step=50):
    """Which objects does this feature actually measure? Blank out each object in turn and
    see whether the feature values change (on every `step`-th path). Names can drift
    (fridge -> light source); the objects a feature measures do not."""
    from gridworld import all_trajectories
    paths = [to_flat(t) for t in all_trajectories(env)[::step]]

    def values(e):
        out = []
        for p in paths:
            try:
                out.append(float(np.asarray(feature["fn"](e, p)).reshape(-1)[0]))
            except Exception:
                out.append(np.nan)
        return np.array(out)

    with np.errstate(all="ignore"):
        base = values(env)
        found = []
        for k in range(1, 4):
            if not env.get(f"objects{k} pos"):
                continue
            blanked = dict(env, **{f"objects{k} pos": []})
            if not np.allclose(values(blanked), base, equal_nan=True):
                found.append(env[f"objects{k} type"])
    return found


def _match_memory(proposed, memory, log):
    """Match by name, then by the objects the archived feature measures, then one LLM call."""
    for f in memory:
        if _same(f["name"], proposed):
            return f
    words = re.sub(r"[^a-z ]", " ", proposed.lower()).split()
    for f in memory:  # e.g. proposed 'distance to fridge' vs archived 'light source' that measures the fridge
        if len(f.get("refers_to", [])) == 1 and f["refers_to"][0].lower() in words:
            return f
    archive = "\n".join(f"{i + 1}. {f['name']}" + (f" (in practice it measures: {', '.join(f['refers_to'])})"
                                                   if f.get("refers_to") else "") for i, f in enumerate(memory))
    answer = llm.chat(MEMORY_MATCH.format(proposed=proposed, archive=archive)).strip()
    m = re.search(r"\d+", answer)
    if m and "NONE" not in answer.upper() and 1 <= int(m.group()) <= len(memory):
        return memory[int(m.group()) - 1]
    log.append(("MEMORY", f"no archived match for '{proposed}'"))
    return None


# ------------------------------------------------------------------ FLEX
OPS = {"add": op_add, "generalize": op_generalize, "mask": op_mask}


def flex_update(features, env, test_traj, instruction, history, correction,
                ops=("add", "generalize", "mask"), verifier=None, memory=None):
    """One FLEX round: apply the chosen operations in order (paper: ADD -> GENERALIZE -> MASK).
    ops=("add",) gives the ALGAE-style add-only baseline.
    verifier: optional demo check for MASK (improvement 3); None = the paper's FLEX.
    memory:   optional list used as feature archive (improvement 1); None = the paper's FLEX."""
    log = []
    for op in ops:
        features = OPS[op](features, env, test_traj, instruction, history, correction, log,
                           verifier=verifier, memory=memory)
    return features, log


# ------------------------------------------------------------- quick demo
if __name__ == "__main__":
    from gridworld import make_env, all_trajectories, render
    from irl import true_rewards, evaluate

    # RQ1 "All Three" scenario (Table 2): start with [goal, fridge]
    domain, seed = "kitchen", 0
    env = make_env(domain, seed)
    trajs = all_trajectories(env)
    true_r = true_rewards(domain, env, trajs)

    features = [hand_feature("distance to goal", "goal", np.inf), hand_feature("distance to fridge", "fridge")]
    instruction = "Navigate to the goal."
    correction = "Don't burn yourself on the stove."

    rhat, idx, _ = evaluate([f["fn"] for f in features], domain, env, trajs, true_r, seed=seed)
    print(f"BEFORE: {names(features)} -> R_hat = {rhat:.2f}")

    features, log = flex_update(features, env, trajs[0], instruction, [], correction)
    for step, msg in log:
        print(f"  [{step}] {msg}")

    rhat, idx, _ = evaluate([f["fn"] for f in features], domain, env, trajs, true_r, seed=seed)
    print(f"AFTER:  {names(features)} -> R_hat = {rhat:.2f}")
    print(render(env, trajs[idx]))
    for f in features:
        print(f"\n--- code for '{f['name']}' ---\n{f['code']}")
    llm.print_usage()
