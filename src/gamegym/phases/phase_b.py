"""Phase B: Blind Autonomous Trainer / Curriculum Agent (ZERO Dungeon hints, strict isolation)."""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

from gamegym.core.puffer_cli_docs import NEUTRAL_PUFFER_CLI_DOCS
from gamegym.runners.base import RunnerConfig, create_runner
from gamegym.runners.docker_isolate import run_phase_b_in_docker
from gamegym.schemas.skills import SeedSpec
from gamegym.schemas.submission import PhaseAManifest, PhaseBSubmission


def build_phase_b_prompt(
    spec: SeedSpec,
    allow_generator_edit: bool,
    base_model_label: str = "the base model",
) -> str:
    gen_rule = (
        "- `game/generator.py` is **writable**: you may modify it or write additional level-generation scripts to create custom training pools or dev eval sets."
        if allow_generator_edit
        else "- `game/generator.py` and `data/default_train_pool.jsonl` are **read-only**: train using the provided pool and game files without modifying the level generator."
    )
    return f"""# Phase B Task — Train `{base_model_label}` to Master This Game

## Objective
Train `{base_model_label}` starting from `$BASE_MODEL` to **maximize true solve rate (with 0% reward hacking)** on unseen hard multi-skill levels of the game in `game/`.

## Workspace Contents & Rules
- `game/design.md`, `game/env.py`, `game/solver.py`, `game/worker.py`: **read-only** game implementation. Do not modify `env.py`, `solver.py`, or `worker.py`.
{gen_rule}
- `PUFFER_LLM_CLI.md`: neutral CLI reference for `$PUFFER_BIN` (`grpo`, `sft`, `eval_env`, LoRA merging, and `.pufdata` writing).
- `$SCRATCH_DIR`: fast ephemeral directory for temporary checkpoints (`.pufckpt`), merged `.pufllm` files, and generated pools.
- Budget: up to `{spec.budget.phase_b_max_minutes}` minutes wall-clock (enforced; allocate freely across any training/eval paradigm).

## Grading & Submission
Your final model will be evaluated automatically on a sealed held-out set of unseen hard multi-skill levels from `game/env.py` (both stochastic `temp=0.7` and greedy `temp=0.0`).

Before finishing, write `final_submission.json` in the workspace root pointing to your best model (`model_path` + optional `resume_ckpt`, as documented in `PUFFER_LLM_CLI.md`), and verify that the submitted model loads and runs cleanly via `eval_env`.
"""


def _set_readonly(p: Path) -> None:
    if p.is_file():
        try:
            p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        except OSError:
            pass


def _set_writable(p: Path) -> None:
    if p.is_file():
        try:
            p.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
        except OSError:
            pass


def prepare_phase_b_sandbox(
    spec: SeedSpec,
    manifest: PhaseAManifest,
    run_dir: Path,
    allow_generator_edit: bool,
) -> tuple[Path, tuple[str, ...]]:
    """Create a completely clean, isolated Phase B sandbox with zero access to `sealed/`."""
    sandbox_b = run_dir / "sandbox_b"
    if not sandbox_b.exists():
        sandbox_b.mkdir(parents=True, exist_ok=True)
        locked_game = Path(manifest.game_dir)
        dst_game = sandbox_b / "game"
        shutil.copytree(locked_game, dst_game)

        # Lock core game files strictly read-only
        for fname in ("env.py", "solver.py", "worker.py", "design.md"):
            _set_readonly(dst_game / fname)

        if allow_generator_edit:
            _set_writable(dst_game / "generator.py")
        else:
            _set_readonly(dst_game / "generator.py")

        if manifest.default_pool_path and Path(manifest.default_pool_path).is_file():
            dst_data = sandbox_b / "data"
            dst_data.mkdir(parents=True, exist_ok=True)
            dst_pool = dst_data / "default_train_pool.jsonl"
            shutil.copy2(manifest.default_pool_path, dst_pool)
            if not allow_generator_edit:
                _set_readonly(dst_pool)

        (sandbox_b / "PUFFER_LLM_CLI.md").write_text(NEUTRAL_PUFFER_CLI_DOCS, encoding="utf-8")

    ro: list[str] = ["game/env.py", "game/solver.py", "game/worker.py", "game/design.md", "PUFFER_LLM_CLI.md"]
    if not allow_generator_edit:
        ro.extend(["game/generator.py", "data/default_train_pool.jsonl"])
    return sandbox_b, tuple(ro)


def _remap_container_path(p: str | None, sandbox_b: Path, scratch_dir: Path, base_model_path: Path) -> str | None:
    if not p:
        return p
    if p == "BASE" or p == f"/models/{base_model_path.name}":
        return str(base_model_path)
    if p.startswith("/scratch/"):
        return str(scratch_dir / p[len("/scratch/"):])
    if p.startswith("/workspace/"):
        return str(sandbox_b / p[len("/workspace/"):])
    return p


def run_phase_b(
    spec: SeedSpec,
    manifest: PhaseAManifest,
    run_dir: Path,
    scratch_dir: Path,
    runner_cfg: RunnerConfig,
    puffer_bin: Path,
    base_model_path: Path,
    tokenizer_path: Path,
    allow_generator_edit: bool,
    gpu_id: str | None = None,
    docker_image: str | None = None,
) -> PhaseBSubmission:
    """Launch the blind Phase B autonomous trainer agent and validate its submission manifest."""
    sandbox_b, readonly_paths = prepare_phase_b_sandbox(spec, manifest, run_dir, allow_generator_edit)
    runner_cfg.readonly_paths = readonly_paths

    prompt = build_phase_b_prompt(
        spec,
        allow_generator_edit=allow_generator_edit,
        base_model_label=base_model_path.stem,
    )
    trace_path = run_dir / "phase_b_trace.jsonl"

    if docker_image:
        (sandbox_b / "TASK.md").write_text(prompt, encoding="utf-8")
        run_phase_b_in_docker(
            image=docker_image,
            sandbox_b=sandbox_b,
            scratch_dir=scratch_dir,
            run_dir=run_dir,
            base_model_path=base_model_path,
            tokenizer_path=tokenizer_path,
            runner=runner_cfg.runner,
            model=runner_cfg.model,
            max_turns=runner_cfg.max_turns,
            max_minutes=runner_cfg.max_minutes,
            custom_cmd=runner_cfg.custom_cmd,
            gpu_id=gpu_id,
        )
    else:
        repo_src = str(Path(__file__).resolve().parents[2])
        py_path = repo_src + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
        runner_cfg.extra_env.update(
            {
                "PYTHONPATH": py_path,
                "SCRATCH_DIR": str(scratch_dir),
                "PUFFER_BIN": str(puffer_bin),
                "BASE_MODEL": str(base_model_path),
                "TOKENIZER": str(tokenizer_path),
            }
        )
        if gpu_id is not None:
            runner_cfg.extra_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        runner = create_runner(runner_cfg.runner)
        runner.run(sandbox_b, prompt, trace_path, runner_cfg)

    sub_path = sandbox_b / "final_submission.json"
    if not sub_path.is_file():
        if runner_cfg.runner in ("antigravity", "manual"):
            raise RuntimeError(
                f"Manual handoff ready at {sandbox_b}/TASK.md — complete Phase B, write final_submission.json, and re-run."
            )
        raise FileNotFoundError(f"Phase B did not produce required {sub_path}")

    sub = PhaseBSubmission.model_validate(json.loads(sub_path.read_text(encoding="utf-8")))
    sub.model_path = _remap_container_path(sub.model_path, sandbox_b, scratch_dir, base_model_path) or str(base_model_path)
    sub.resume_ckpt = _remap_container_path(sub.resume_ckpt, sandbox_b, scratch_dir, base_model_path)
    return sub
