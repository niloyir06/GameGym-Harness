"""Phase B: Blind Autonomous Trainer / Curriculum Agent (ZERO Dungeon hints, strict isolation)."""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path
from typing import Literal

from gamegym.core.puffer_cli_docs import NEUTRAL_PUFFER_CLI_DOCS
from gamegym.core.puffer_transformer_docs import NEUTRAL_PUFFER_TRANSFORMER_CLI_DOCS
from gamegym.runners.base import RunnerConfig, create_runner
from gamegym.runners.docker_isolate import run_phase_b_in_docker, run_phase_b_rl_in_docker
from gamegym.schemas.c_game import compile_puffer_rl, default_puffer_transformer_dir, is_dual_interface_game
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


def build_phase_b_rl_prompt(
    spec: SeedSpec,
    allow_generator_edit: bool,
) -> str:
    b = spec.budget
    gen_rule = (
        "- `game/generator.py` is **writable**: you may modify it or write additional level-generation scripts to create custom training pools, practice drills, or dev eval sets, then pack `.jsonl` -> `.gbin` using `python3 -m gamegym.schemas.c_game pack`."
        if allow_generator_edit
        else "- `game/generator.py`, `data/default_train_pool.jsonl`, and `data/default_train_pool.gbin` are **read-only**: train using the provided pool and game files without modifying the level generator."
    )
    return f"""# Phase B Task — Train a From-Scratch RL Transformer (`puffer_rl`) to Master This Game

## Objective
Train a from-scratch PPO Transformer policy using `$PUFFER_RL_BIN` to **maximize true solve rate (with 0% reward hacking)** on unseen hard multi-skill levels of the game in `game/`.

## Fixed Policy Architecture (DO NOT CHANGE)
The sealed grader loads your `.bin` checkpoint with these exact `[policy]` parameters:
- `policy.num_layers = {b.rl_num_layers}`
- `policy.hidden_size = {b.rl_hidden_size}`
- `policy.num_heads = {b.rl_num_heads}`
- `policy.num_kv_heads = {b.rl_num_kv_heads}`
- `policy.ffn_mult = {b.rl_ffn_mult}`
- `policy.ffn_type = {b.rl_ffn_type}`

## Workspace Contents & Rules
- `game/design.md`, `game/game_core.h`, `game/env.py`, `game/solver.py`, `game/worker.py`: **read-only** game implementation. Do not modify them.
{gen_rule}
- `PUFFER_RL_CLI.md`: neutral CLI reference for `$PUFFER_RL_BIN` (`train`, `eval`, curriculum syntax, and `.gbin` packing).
- `$SCRATCH_DIR`: fast ephemeral directory for temporary checkpoints (`.bin`), logs, curricula, and generated pools.
- Budget: up to `{spec.budget.phase_b_max_minutes}` minutes wall-clock (enforced; allocate freely across training, curriculum design, reward shaping, hyperparameter tuning, and dev evals).

## Grading & Submission
Your final `.bin` checkpoint will be evaluated automatically on a sealed held-out set of unseen hard multi-skill levels (`heldout_test.gbin`) over `{b.rl_eval_repeats}` repeats per level with the locked `[policy]` settings above.

Before finishing, write `final_submission.json` in the workspace root (`trainer="puffer-transformer"`, `checkpoint_path="<path.bin>"`, optional `curriculum_path`, as documented in `PUFFER_RL_CLI.md`), and verify that the submitted checkpoint loads and runs cleanly via `$PUFFER_RL_BIN eval --headless`.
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
    trainer: Literal["puffer-llm", "puffer-transformer"] = "puffer-llm",
    sandbox_name: str = "sandbox_b",
) -> tuple[Path, tuple[str, ...]]:
    """Create a completely clean, isolated Phase B sandbox with zero access to `sealed/`."""
    sandbox_b = run_dir / sandbox_name
    if not sandbox_b.exists():
        sandbox_b.mkdir(parents=True, exist_ok=True)
        locked_game = Path(manifest.game_dir)
        dst_game = sandbox_b / "game"
        shutil.copytree(locked_game, dst_game)

        # Lock core game files strictly read-only
        for fname in ("game_core.h", "env.py", "solver.py", "worker.py", "design.md"):
            _set_readonly(dst_game / fname)

        if allow_generator_edit:
            _set_writable(dst_game / "generator.py")
        else:
            _set_readonly(dst_game / "generator.py")

        dst_data = sandbox_b / "data"
        if manifest.default_pool_path and Path(manifest.default_pool_path).is_file():
            dst_data.mkdir(parents=True, exist_ok=True)
            dst_pool = dst_data / "default_train_pool.jsonl"
            shutil.copy2(manifest.default_pool_path, dst_pool)
            if not allow_generator_edit:
                _set_readonly(dst_pool)

        if manifest.default_pool_gbin_path and Path(manifest.default_pool_gbin_path).is_file():
            dst_data.mkdir(parents=True, exist_ok=True)
            dst_gbin = dst_data / "default_train_pool.gbin"
            shutil.copy2(manifest.default_pool_gbin_path, dst_gbin)
            if not allow_generator_edit:
                _set_readonly(dst_gbin)

        if trainer == "puffer-transformer":
            (sandbox_b / "PUFFER_RL_CLI.md").write_text(NEUTRAL_PUFFER_TRANSFORMER_CLI_DOCS, encoding="utf-8")
        else:
            (sandbox_b / "PUFFER_LLM_CLI.md").write_text(NEUTRAL_PUFFER_CLI_DOCS, encoding="utf-8")

    ro: list[str] = ["game/game_core.h", "game/env.py", "game/solver.py", "game/worker.py", "game/design.md"]
    ro.append("PUFFER_RL_CLI.md" if trainer == "puffer-transformer" else "PUFFER_LLM_CLI.md")
    if not allow_generator_edit:
        ro.extend(["game/generator.py", "data/default_train_pool.jsonl", "data/default_train_pool.gbin"])
    return sandbox_b, tuple(ro)


def _remap_container_path(
    p: str | None,
    sandbox_b: Path,
    scratch_dir: Path,
    base_model_path: Path | None = None,
) -> str | None:
    if not p:
        return p
    if base_model_path is not None and (p == "BASE" or p == f"/models/{base_model_path.name}"):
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
    puffer_bin: Path | None = None,
    base_model_path: Path | None = None,
    tokenizer_path: Path | None = None,
    allow_generator_edit: bool = True,
    gpu_id: str | None = None,
    docker_image: str | None = None,
    trainer: Literal["puffer-llm", "puffer-transformer"] = "puffer-llm",
    sandbox_name: str = "sandbox_b",
    trace_filename: str = "phase_b_trace.jsonl",
    puffer_transformer_dir: Path | None = None,
    rl_arch: str | None = None,
) -> PhaseBSubmission:
    """Launch the blind Phase B autonomous trainer agent and validate its submission manifest."""
    sandbox_b, readonly_paths = prepare_phase_b_sandbox(
        spec, manifest, run_dir, allow_generator_edit, trainer=trainer, sandbox_name=sandbox_name
    )
    runner_cfg.readonly_paths = readonly_paths
    trace_path = run_dir / trace_filename

    if trainer == "puffer-transformer":
        locked_game = Path(manifest.game_dir)
        if not manifest.dual_interface or not is_dual_interface_game(locked_game):
            raise RuntimeError(
                f"trainer='puffer-transformer' requires a dual-interface game with game_core.h in {locked_game}"
            )
        pt_dir = (puffer_transformer_dir or default_puffer_transformer_dir()).resolve()
        puffer_rl_bin = run_dir / "locked" / ("puffer_rl_docker" if docker_image else "puffer_rl")
        if not puffer_rl_bin.is_file():
            compile_puffer_rl(
                game_core_h=locked_game / "game_core.h",
                out_bin=puffer_rl_bin,
                puffer_transformer_dir=pt_dir,
                arch=rl_arch,
                docker_image=docker_image,
            )
            try:
                puffer_rl_bin.chmod(0o555)
            except OSError:
                pass

        prompt = build_phase_b_rl_prompt(spec, allow_generator_edit=allow_generator_edit)
        if docker_image:
            (sandbox_b / "TASK.md").write_text(prompt, encoding="utf-8")
            run_phase_b_rl_in_docker(
                image=docker_image,
                sandbox_b=sandbox_b,
                scratch_dir=scratch_dir,
                run_dir=run_dir,
                puffer_rl_bin=puffer_rl_bin,
                runner=runner_cfg.runner,
                model=runner_cfg.model,
                max_turns=runner_cfg.max_turns,
                max_minutes=runner_cfg.max_minutes,
                trace_filename=trace_filename,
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
                    "PUFFER_RL_BIN": str(puffer_rl_bin),
                    "PUFFER_CONFIG_DIR": str(pt_dir / "config"),
                    "PUFFER_TRANSFORMER_DIR": str(pt_dir),
                }
            )
            if gpu_id is not None:
                runner_cfg.extra_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            runner = create_runner(runner_cfg.runner)
            runner.run(sandbox_b, prompt, trace_path, runner_cfg)
    else:
        assert puffer_bin and base_model_path and tokenizer_path, (
            "trainer='puffer-llm' requires puffer_bin, base_model_path, and tokenizer_path"
        )
        prompt = build_phase_b_prompt(
            spec,
            allow_generator_edit=allow_generator_edit,
            base_model_label=base_model_path.stem,
        )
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
    sub.trainer = trainer
    if trainer == "puffer-transformer":
        if not sub.checkpoint_path:
            raise ValueError(f"{sub_path} missing required 'checkpoint_path' for trainer='puffer-transformer'")
        sub.checkpoint_path = _remap_container_path(sub.checkpoint_path, sandbox_b, scratch_dir)
        sub.curriculum_path = _remap_container_path(sub.curriculum_path, sandbox_b, scratch_dir)
    else:
        sub.model_path = (
            _remap_container_path(sub.model_path, sandbox_b, scratch_dir, base_model_path)
            or (str(base_model_path) if base_model_path else "")
        )
        sub.resume_ckpt = _remap_container_path(sub.resume_ckpt, sandbox_b, scratch_dir, base_model_path)
    return sub
