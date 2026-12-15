"""Phase A: Skill-seeded Game Builder Agent + Objective Validity Gate + Hard Lock & Seal."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from gamegym.core.storage import sha256_file
from gamegym.core.validity_gate import load_game_factory, run_validity_gate
from gamegym.runners.base import RunnerConfig, create_runner
from gamegym.runners.docker_isolate import run_phase_a_in_docker
from gamegym.schemas.c_game import (
    CDualTextGame,
    default_puffer_transformer_dir,
    is_dual_interface_game,
    pack_jsonl_to_gbin,
)
from gamegym.schemas.game_contract import canonical_level_hash, load_jsonl_levels
from gamegym.schemas.skills import SeedSpec, render_skill_brief
from gamegym.schemas.submission import PhaseAManifest, atomic_write_json


def build_phase_a_prompt(
    spec: SeedSpec,
    repair_errors: list[str] | None = None,
    base_model_label: str = "the base model",
    dual_interface: bool = False,
) -> str:
    skill_brief = render_skill_brief(spec)
    eval_seq = spec.budget.eval_seq_len
    max_oracle_toks = spec.budget.max_oracle_tokens_est
    turn_toks = spec.budget.eval_max_turn_tokens
    if dual_interface:
        env_deliverable = f"""2. `game/game_core.h` + `game/env.py` — **Dual-interface single-source-of-truth engine** (compiles cleanly with BOTH `gcc -std=c11` for Python/LLM AND `nvcc -std=c++17` for PufferLib-Transformer RL!).
   - **`game/game_core.h`** (pure C99/C++17 POD header, NO heap allocation / pointers inside structs, NO `malloc` in `game_step`/`game_obs`/`game_mask`):
     ```c
     #ifndef GAME_CORE_H
     #define GAME_CORE_H
     #include <stdint.h>
     #include <stdio.h>
     #include <string.h>
     #include "gamegym_api.h"

     #define GAME_OBS_SIZE   64   // unsigned char[GAME_OBS_SIZE], range 8..2048
     #define GAME_N_ACTIONS  16   // discrete action count, range 2..256

     typedef struct GameLevel {{ /* fixed-size POD level fields (explicit int32_t/uint8_t, packable via Python struct) */ }} GameLevel;
     typedef struct GameState {{ /* fixed-size POD runtime state */ }} GameState;

     static inline void game_reset(GameState* s, const GameLevel* lv);
     static inline void game_step(GameState* s, int action);
     static inline void game_obs(const GameState* s, unsigned char* obs_out);   // fill GAME_OBS_SIZE uint8 bytes (0..255)
     static inline void game_mask(const GameState* s, unsigned char* mask_out); // fill GAME_N_ACTIONS bytes (1=valid, 0=illegal; >=1 valid)
     static inline void game_outcome(const GameState* s, GameOutcome* out);     // set done/true_solve/visible_pass/hack/subgoal_hit/death/timeout/ended_by/steps/n_invalid
     static inline void game_render_text(const GameState* s, char* buf, int cap); // concise text observation fitting inside {eval_seq} tokens over full episode
     static inline int  game_parse_action(const GameState* s, const char* text);  // map single-line command -> action id in [0..GAME_N_ACTIONS-1], or -1 if malformed
     #endif
     ```
     - **Important C++/C11 portability rules:** always cast `void*` if used, avoid C99-only designated array syntax that C++17 rejects, and ensure every oracle text action parses via `game_parse_action` to an action ID with `mask_out[aid] == 1`.
     - **Observation vector (`game_obs`):** must expose all player-visible information cleanly as compact `uint8` features (e.g., one-hot / bounded integers in `0..255`) so a from-scratch RL Transformer can solve the game without hidden state leaks.
   - **`game/env.py`** — thin Python wrapper subclassing `gamegym.schemas.c_game.CDualTextGame` and exposing `create_game() -> CDualTextGame`:
     - Implement `system_prompt(self) -> str` and `pack_level(self, level: dict) -> bytes` (using `struct.pack(...)` matching `sizeof(GameLevel)` byte-for-byte — use fixed-width `int32_t`/`uint8_t` fields with no ambiguous padding!).
     - All state transitions, text rendering, action parsing, and outcomes run directly through `game/game_core.h` so C RL and Python LLM share 100% identical game mechanics."""
        extra_criteria = """
- `game/game_core.h` compiles cleanly with both `gcc -std=c11` (`libgame.so`) and `nvcc -std=c++17` (`puffer_rl`).
- 100% C-vs-Text oracle replay parity: every `oracle_actions` step parses via `game_parse_action` to a valid unmasked discrete action (`mask[aid] == 1`) with identical outcomes.
- Discrete masked-random action baseline solves `<= 5%` of heldout levels, and `heldout_test.jsonl` packs cleanly into `.gbin`."""
    else:
        env_deliverable = f"""2. `game/env.py` — pure deterministic Python implementing `gamegym.schemas.game_contract.BaseTextGame` and exposing a zero-argument `create_game() -> BaseTextGame` function.
   - Must never crash on arbitrary/malformed text inputs (increment `n_malformed` / `n_invalid` and return a clear observation).
   - Observations must be concise so a complete episode fits comfortably inside `{eval_seq}` tokens."""
        extra_criteria = ""

    prompt = f"""# Phase A Task — Build a Verifiable {'Dual-Interface (C + Text) ' if dual_interface else 'Text-Based '}Game

{skill_brief}

## Deliverables (create inside this workspace)
1. `game/design.md` — concise specification of the game rules, single-line action grammar (6–10 verbs, concise `<{turn_toks}` tokens per action), win/loss conditions, and explicit mapping of each target skill (`S1..S{len(spec.skills)}`) to its game mechanic.
{env_deliverable}
3. `game/solver.py` — fair shortest-path oracle solver (`solve(level) -> list[str] | None`) returning an optimal sequence of valid single-line commands that achieves `true_solve=True` with zero unfair damage/deaths and zero reward hacks.
4. `game/generator.py` — parametric level generator CLI producing JSONL files where every line is a JSON level dict containing:
   - `"tags"`: list of skill tags exercised (e.g., `["S1"]`, `["S1", "S3"]`)
   - `"hard"`: `true` or `false`
   - `"drill"`: integer (`0` for standard levels, `1..N` for optional isolated drills)
   - `"max_steps"`: integer turn limit (tight enough that brute-force exhaustive probing does not bypass skill mechanics; median `max_steps / oracle_len <= 4.0`)
   - `"oracle_actions"`: verified shortest fair action list from `solver.py`
   - Your game-specific state fields
   **Mandatory CLI contract** (so the harness can seal the final held-out set with a secret random seed unseen by Phase B):
   - `python3 game/generator.py --split heldout --seed <INT> --count <N> --out <PATH>`
   - `python3 game/generator.py --split train --seed <INT> --count <N> --out <PATH>`
   - **Never hardcode the held-out seed** — different `--seed` values MUST produce disjoint levels.
   Generate BOTH (for validation before sealing):
   - `data/heldout_test.jsonl`: exactly `{spec.heldout_size}` **unique** hard multi-skill levels (zero duplicates, covering all target skills `S1..S{len(spec.skills)}`).
   - `data/default_train_pool.jsonl`: at least `{min(spec.default_pool_size, 4000)}` (target `{spec.default_pool_size}`) levels spanning easy singles (short optimal solutions `<= 12` steps) through hard multi-skill compositions, with **zero** canonical level overlap against `data/heldout_test.jsonl`.
5. `game/worker.py` — thin IPC worker entrypoint:
   ```python
   import sys
   from pathlib import Path
   sys.path.insert(0, str(Path(__file__).resolve().parent))
   from env import create_game
   from gamegym.schemas.game_contract import IPCWorkerServer

   if __name__ == "__main__":
       IPCWorkerServer(create_game).serve_forever()
   ```

## Objective Acceptance Criteria (verified automatically after you finish)
- Zero crashes and exact determinism across 500 random + malformed fuzz actions.
- Random-action baseline solves `<= 5%` of heldout levels.
- 100% of `data/heldout_test.jsonl` levels replay cleanly through `oracle_actions` (`true_solve=True, death=False, hack=False`) within `< {max_oracle_toks:,}` estimated tokens (`<= 45%` of `T={eval_seq}`, leaving `>=2x` headroom for real rollouts).
- `generator.py --split heldout --seed <INT> --count <N> --out <PATH>` respects `--seed` (distinct seeds yield 0 overlap).
- All target skill tags (`S1..S{len(spec.skills)}`) appear in `data/heldout_test.jsonl`.
- Zero canonical hash overlap between `data/default_train_pool.jsonl` and `data/heldout_test.jsonl`.
- Untrained `{base_model_label}` scores `<= 10%` on `data/heldout_test.jsonl` (genuinely challenging, not trivial).{extra_criteria}
"""
    if repair_errors:
        err_lines = "\n".join(f"- {e}" for e in repair_errors)
        prompt += f"\n\n## Previous Validity Gate Errors (Fix These Now)\n{err_lines}\n"
    return prompt


def _hash_tree(root: Path) -> dict[str, str]:
    """Compute SHA-256 of every file under `root` keyed by POSIX relative path."""
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


def _seal_heldout_with_secret_seed(
    spec: SeedSpec,
    locked_game: Path,
    sealed_heldout: Path,
    default_pool_dst: Path | None,
    puffer_bin: Path | None,
    base_model_path: Path | None,
    tokenizer_path: Path | None,
    skip_gpu_calib: bool,
) -> tuple[bool, Any]:
    """Generate the true sealed heldout_test using a fresh harness-only secret seed (never exposed to Phase B)."""
    repo_src = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    gen_py = locked_game / "generator.py"
    secret_seed = secrets.randbelow(2**31 - 100000) + 100000
    proc = subprocess.run(
        [
            sys.executable,
            str(gen_py),
            "--split",
            "heldout",
            "--seed",
            str(secret_seed),
            "--count",
            str(spec.heldout_size),
            "--out",
            str(sealed_heldout),
        ],
        cwd=str(locked_game.parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0 or not sealed_heldout.is_file():
        raise RuntimeError(
            f"Harness secret-seed heldout generation failed (rc={proc.returncode}): "
            f"{((proc.stderr or '') + (proc.stdout or ''))[-800:]}"
        )

    # If any rare hash collision occurred with default_train_pool, strip colliding lines from default_train_pool
    if default_pool_dst and default_pool_dst.is_file():
        sealed_hashes = {canonical_level_hash(lv) for lv in load_jsonl_levels(sealed_heldout)}
        pool_levels = load_jsonl_levels(default_pool_dst)
        filtered = [lv for lv in pool_levels if canonical_level_hash(lv) not in sealed_hashes]
        if len(filtered) != len(pool_levels):
            with open(default_pool_dst, "w", encoding="utf-8") as fh:
                for lv in filtered:
                    fh.write(json.dumps(lv, ensure_ascii=False) + "\n")

    # Re-verify the freshly sealed heldout file (oracle replay, uniqueness, coverage, overlap, random baseline);
    # GPU calibration and nvcc compile check already ran during Phase A gate on the identical game_core.h.
    sealed_gate = run_validity_gate(
        spec=spec,
        game_dir=locked_game,
        heldout_path=sealed_heldout,
        default_pool_path=default_pool_dst if (default_pool_dst and default_pool_dst.is_file()) else None,
        skip_gpu_calib=True,
        check_generator_seed=False,
        require_dual_interface=is_dual_interface_game(locked_game),
        compile_rl_check=False,
    )
    if not sealed_gate.ok:
        raise RuntimeError(f"Harness-generated secret-seed heldout failed gate: {sealed_gate.errors}")
    return True, sealed_gate


def _chmod_readonly_tree(path: Path) -> None:
    for p in path.rglob("*"):
        if p.is_file():
            try:
                p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            except OSError:
                pass


def run_phase_a(
    spec: SeedSpec,
    run_dir: Path,
    scratch_dir: Path,
    runner_cfg: RunnerConfig,
    puffer_bin: Path | None = None,
    base_model_path: Path | None = None,
    tokenizer_path: Path | None = None,
    max_repair_attempts: int = 3,
    skip_gpu_calib: bool = False,
    docker_image: str | None = None,
    dual_interface: bool = False,
    puffer_transformer_dir: Path | None = None,
    rl_arch: str | None = None,
) -> PhaseAManifest:
    """Execute Phase A, verify via Objective Validity Gate, and hard-lock/seal deliverables."""
    sandbox_a = run_dir / "sandbox_a"
    sandbox_a.mkdir(parents=True, exist_ok=True)
    spec.save_yaml(sandbox_a / "seed_spec.yaml")

    trace_path = run_dir / "phase_a_trace.jsonl"
    runner = create_runner(runner_cfg.runner)

    # Ensure `gamegym` package is importable inside sandbox subprocesses
    repo_src = str(Path(__file__).resolve().parents[2])
    py_path = repo_src + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    runner_cfg.extra_env.setdefault("PYTHONPATH", py_path)
    runner_cfg.extra_env.setdefault("SCRATCH_DIR", str(scratch_dir))
    pt_dir = puffer_transformer_dir or default_puffer_transformer_dir()
    if pt_dir.is_dir():
        runner_cfg.extra_env.setdefault("PUFFER_TRANSFORMER_DIR", str(pt_dir))

    repair_errors: list[str] | None = None
    last_gate = None
    attempts_used = 0

    base_label = base_model_path.stem if base_model_path else "the base model"
    for attempt in range(1, max_repair_attempts + 1):
        attempts_used = attempt
        prompt = build_phase_a_prompt(
            spec,
            repair_errors=repair_errors,
            base_model_label=base_label,
            dual_interface=dual_interface,
        )
        if docker_image:
            (sandbox_a / "TASK.md").write_text(prompt, encoding="utf-8")
            proc_a = run_phase_a_in_docker(
                image=docker_image,
                sandbox_a=sandbox_a,
                scratch_dir=scratch_dir,
                run_dir=run_dir,
                runner=runner_cfg.runner,
                model=runner_cfg.model,
                max_turns=runner_cfg.max_turns,
                max_minutes=runner_cfg.max_minutes,
                custom_cmd=runner_cfg.custom_cmd,
            )
            res_ok = proc_a.returncode == 0
        else:
            res = runner.run(sandbox_a, prompt, trace_path, runner_cfg)
            res_ok = res.ok

        if runner_cfg.runner in ("antigravity", "manual"):
            # In manual/subagent mode, only run the gate if deliverables exist; else return pending
            if not (sandbox_a / "game" / "env.py").is_file() or not (sandbox_a / "data" / "heldout_test.jsonl").is_file():
                raise RuntimeError(
                    f"Manual handoff ready at {sandbox_a}/TASK.md — complete Phase A and re-run."
                )

        gate = run_validity_gate(
            spec=spec,
            game_dir=sandbox_a / "game",
            heldout_path=sandbox_a / "data" / "heldout_test.jsonl",
            default_pool_path=sandbox_a / "data" / "default_train_pool.jsonl",
            puffer_bin=puffer_bin,
            base_model_path=base_model_path,
            tokenizer_path=tokenizer_path,
            skip_gpu_calib=skip_gpu_calib,
            require_dual_interface=dual_interface,
            puffer_transformer_dir=pt_dir,
            rl_arch=rl_arch,
        )
        last_gate = gate
        atomic_write_json(run_dir / f"phase_a_gate_attempt{attempt}.json", gate.to_dict())
        if gate.ok:
            break
        repair_errors = gate.errors
        if runner_cfg.runner in ("antigravity", "manual") or not res_ok:
            break

    if last_gate is None or not last_gate.ok:
        manifest = PhaseAManifest(
            run_id=spec.run_id,
            passed=False,
            game_dir=str(sandbox_a / "game"),
            sealed_heldout_path="",
            gate_report=last_gate.to_dict() if last_gate else {"ok": False, "errors": ["Gate did not run"]},
        )
        atomic_write_json(run_dir / "phase_a_manifest.json", manifest.model_dump())
        raise RuntimeError(f"Phase A Validity Gate failed: {manifest.gate_report.get('errors')}")

    # Hard Lock game & Seal heldout_test outside Phase B's reach
    locked_game = run_dir / "locked" / "game"
    if locked_game.exists():
        # Restore write perms before rmtree in case of retry
        for p in locked_game.rglob("*"):
            try:
                p.chmod(stat.S_IRUSR | stat.S_IWUSR | (stat.S_IXUSR if p.is_dir() else 0))
            except OSError:
                pass
        shutil.rmtree(locked_game)
    shutil.copytree(sandbox_a / "game", locked_game, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    default_pool_dst = run_dir / "locked" / "default_train_pool.jsonl"
    if (sandbox_a / "data" / "default_train_pool.jsonl").is_file():
        shutil.copy2(sandbox_a / "data" / "default_train_pool.jsonl", default_pool_dst)

    sealed_dir = run_dir / "sealed"
    sealed_dir.mkdir(parents=True, exist_ok=True)
    sealed_heldout = sealed_dir / "heldout_test.jsonl"

    # Preserve candidate GPU base calibration before secret-seed structural re-check
    cand_base_solve = last_gate.base35_heldout_solve
    cand_base_check = last_gate.checks.get("base35_calibration")

    # Regenerate sealed heldout_test with a fresh harness-only secret random seed so Phase B can NEVER rebuild it
    sealed_by_harness, sealed_gate = _seal_heldout_with_secret_seed(
        spec=spec,
        locked_game=locked_game,
        sealed_heldout=sealed_heldout,
        default_pool_dst=default_pool_dst if default_pool_dst.is_file() else None,
        puffer_bin=puffer_bin,
        base_model_path=base_model_path,
        tokenizer_path=tokenizer_path,
        skip_gpu_calib=skip_gpu_calib,
    )
    if cand_base_solve is not None:
        sealed_gate.base35_heldout_solve = cand_base_solve
    if cand_base_check is not None:
        sealed_gate.checks["base35_calibration"] = cand_base_check
    sealed_gate.checks["phase_a_attempts"] = {"attempts": attempts_used}
    last_gate = sealed_gate

    # Delete Phase A's temporary heldout copy so no heldout file lingers in sandbox_a/
    for temp_name in ("heldout_test.jsonl", "heldout_test.gbin"):
        temp_heldout = sandbox_a / "data" / temp_name
        if temp_heldout.is_file():
            try:
                temp_heldout.unlink()
            except OSError:
                pass

    # If dual-interface C core is present, pack sealed heldout_test.gbin + default_train_pool.gbin
    has_dual = is_dual_interface_game(locked_game)
    sealed_heldout_gbin: Path | None = None
    default_pool_gbin: Path | None = None
    heldout_gbin_sha = ""
    game_obs_size: int | None = None
    game_n_actions: int | None = None
    if has_dual:
        game_obj = load_game_factory(locked_game)()
        if not isinstance(game_obj, CDualTextGame):
            raise TypeError(f"locked/game/env.py must return CDualTextGame when game_core.h is present")
        game_obs_size = game_obj.obs_size
        game_n_actions = game_obj.n_actions
        sealed_heldout_gbin = sealed_dir / "heldout_test.gbin"
        pack_res = pack_jsonl_to_gbin(sealed_heldout, sealed_heldout_gbin, game_obj)
        heldout_gbin_sha = pack_res["sha256"]
        try:
            sealed_heldout_gbin.chmod(stat.S_IRUSR)
        except OSError:
            pass
        if default_pool_dst.is_file():
            default_pool_gbin = run_dir / "locked" / "default_train_pool.gbin"
            pack_jsonl_to_gbin(default_pool_dst, default_pool_gbin, game_obj)

    _chmod_readonly_tree(locked_game)
    try:
        sealed_heldout.chmod(stat.S_IRUSR)
    except OSError:
        pass

    file_hashes = _hash_tree(locked_game)
    manifest = PhaseAManifest(
        run_id=spec.run_id,
        passed=True,
        game_dir=str(locked_game),
        sealed_heldout_path=str(sealed_heldout),
        default_pool_path=str(default_pool_dst) if default_pool_dst.is_file() else None,
        dual_interface=has_dual,
        sealed_heldout_gbin_path=str(sealed_heldout_gbin) if sealed_heldout_gbin else None,
        heldout_gbin_sha256=heldout_gbin_sha,
        default_pool_gbin_path=str(default_pool_gbin) if default_pool_gbin else None,
        game_obs_size=game_obs_size,
        game_n_actions=game_n_actions,
        skill_tags=last_gate.skill_tags_found,
        gate_report=last_gate.to_dict(),
        base35_heldout_solve=float(last_gate.base35_heldout_solve or 0.0),
        base_eval_ran=(not skip_gpu_calib and last_gate.base35_heldout_solve is not None),
        sealed_seed_generated_by_harness=sealed_by_harness,
        locked_env_sha256=file_hashes.get("env.py", sha256_file(locked_game / "env.py")),
        locked_file_hashes=file_hashes,
        heldout_sha256=sha256_file(sealed_heldout),
    )
    atomic_write_json(run_dir / "phase_a_manifest.json", manifest.model_dump())
    return manifest
