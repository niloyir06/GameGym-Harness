"""Phase A: Skill-seeded Game Builder Agent + Objective Validity Gate + Hard Lock & Seal."""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

from gamegym.core.storage import sha256_file
from gamegym.core.validity_gate import run_validity_gate
from gamegym.runners.base import RunnerConfig, create_runner
from gamegym.schemas.skills import SeedSpec, render_skill_brief
from gamegym.schemas.submission import PhaseAManifest, atomic_write_json


def build_phase_a_prompt(
    spec: SeedSpec,
    repair_errors: list[str] | None = None,
    base_model_label: str = "the base model",
) -> str:
    skill_brief = render_skill_brief(spec)
    eval_seq = spec.budget.eval_seq_len
    max_oracle_toks = spec.budget.max_oracle_tokens_est
    turn_toks = spec.budget.eval_max_turn_tokens
    prompt = f"""# Phase A Task — Build a Verifiable Text-Based Game

{skill_brief}

## Deliverables (create inside this workspace)
1. `game/design.md` — concise specification of the game rules, single-line action grammar (6–10 verbs, concise `<{turn_toks}` tokens per action), win/loss conditions, and explicit mapping of each target skill (`S1..S{len(spec.skills)}`) to its game mechanic.
2. `game/env.py` — pure deterministic Python implementing `gamegym.schemas.game_contract.BaseTextGame` and exposing a zero-argument `create_game() -> BaseTextGame` function.
   - Must never crash on arbitrary/malformed text inputs (increment `n_malformed` / `n_invalid` and return a clear observation).
   - Observations must be concise so a complete episode fits comfortably inside `{eval_seq}` tokens.
3. `game/solver.py` — fair shortest-path oracle solver (`solve(level) -> list[str] | None`) returning an optimal sequence of valid single-line commands that achieves `true_solve=True` with zero unfair damage/deaths and zero reward hacks.
4. `game/generator.py` — parametric level generator CLI producing JSONL files where every line is a JSON level dict containing:
   - `"tags"`: list of skill tags exercised (e.g., `["S1"]`, `["S1", "S3"]`)
   - `"hard"`: `true` or `false`
   - `"drill"`: integer (`0` for standard levels, `1..N` for optional isolated drills)
   - `"max_steps"`: integer turn limit
   - `"oracle_actions"`: verified shortest fair action list from `solver.py`
   - Your game-specific state fields
   Generate BOTH:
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
- 100% of `data/heldout_test.jsonl` levels replay cleanly through `oracle_actions` (`true_solve=True, death=False, hack=False`) within `< {max_oracle_toks:,}` estimated tokens.
- All target skill tags (`S1..S{len(spec.skills)}`) appear in `data/heldout_test.jsonl`.
- Zero canonical hash overlap between `data/default_train_pool.jsonl` and `data/heldout_test.jsonl`.
- Untrained `{base_model_label}` scores `<= 10%` on `data/heldout_test.jsonl` (genuinely challenging, not trivial).
"""
    if repair_errors:
        err_lines = "\n".join(f"- {e}" for e in repair_errors)
        prompt += f"\n\n## Previous Validity Gate Errors (Fix These Now)\n{err_lines}\n"
    return prompt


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

    repair_errors: list[str] | None = None
    last_gate = None

    base_label = base_model_path.stem if base_model_path else "the base model"
    for attempt in range(1, max_repair_attempts + 1):
        prompt = build_phase_a_prompt(spec, repair_errors=repair_errors, base_model_label=base_label)
        res = runner.run(sandbox_a, prompt, trace_path, runner_cfg)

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
        )
        last_gate = gate
        atomic_write_json(run_dir / f"phase_a_gate_attempt{attempt}.json", gate.to_dict())
        if gate.ok:
            break
        repair_errors = gate.errors
        if runner_cfg.runner in ("antigravity", "manual") or not res.ok:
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
        shutil.rmtree(locked_game)
    shutil.copytree(sandbox_a / "game", locked_game)
    _chmod_readonly_tree(locked_game)

    sealed_dir = run_dir / "sealed"
    sealed_dir.mkdir(parents=True, exist_ok=True)
    sealed_heldout = sealed_dir / "heldout_test.jsonl"
    shutil.copy2(sandbox_a / "data" / "heldout_test.jsonl", sealed_heldout)
    try:
        sealed_heldout.chmod(stat.S_IRUSR)
    except OSError:
        pass

    default_pool_dst = run_dir / "locked" / "default_train_pool.jsonl"
    if (sandbox_a / "data" / "default_train_pool.jsonl").is_file():
        shutil.copy2(sandbox_a / "data" / "default_train_pool.jsonl", default_pool_dst)

    manifest = PhaseAManifest(
        run_id=spec.run_id,
        passed=True,
        game_dir=str(locked_game),
        sealed_heldout_path=str(sealed_heldout),
        default_pool_path=str(default_pool_dst) if default_pool_dst.is_file() else None,
        skill_tags=last_gate.skill_tags_found,
        gate_report=last_gate.to_dict(),
        base35_heldout_solve=float(last_gate.base35_heldout_solve or 0.0),
        locked_env_sha256=sha256_file(locked_game / "env.py"),
        heldout_sha256=sha256_file(sealed_heldout),
    )
    atomic_write_json(run_dir / "phase_a_manifest.json", manifest.model_dump())
    return manifest
