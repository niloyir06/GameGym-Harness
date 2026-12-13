"""Optional exporter packaging any locked Phase A game as a standard Docker Harbor task."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from gamegym.core.puffer_cli_docs import NEUTRAL_PUFFER_CLI_DOCS
from gamegym.phases.phase_b import build_phase_b_prompt
from gamegym.schemas.skills import SeedSpec


def export_harbor_task(run_dir: Path, out_dir: Path, allow_generator_edit: bool = True) -> Path:
    """Emit a leak-free Harbor container task (`instruction.md`, `environment/`, `tests/test.sh`)."""
    spec = SeedSpec.load_yaml(run_dir / "sandbox_a" / "seed_spec.yaml")
    locked_game = run_dir / "locked" / "game"
    sealed_heldout = run_dir / "sealed" / "heldout_test.jsonl"
    if not locked_game.is_dir() or not sealed_heldout.is_file():
        raise FileNotFoundError(f"Run {run_dir} has not completed Phase A lock/seal")

    env_dir = out_dir / "environment"
    tests_dir = out_dir / "tests"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (env_dir / "game").mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(locked_game, env_dir / "game", dirs_exist_ok=True)
    default_pool = run_dir / "locked" / "default_train_pool.jsonl"
    if default_pool.is_file():
        (env_dir / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(default_pool, env_dir / "data" / "default_train_pool.jsonl")
    (env_dir / "PUFFER_LLM_CLI.md").write_text(NEUTRAL_PUFFER_CLI_DOCS, encoding="utf-8")

    # Sealed heldout lives ONLY inside tests/ (mounted at grading time by Harbor)
    shutil.copy2(sealed_heldout, tests_dir / "heldout_test.jsonl")
    shutil.copytree(locked_game, tests_dir / "locked_game", dirs_exist_ok=True)

    (out_dir / "instruction.md").write_text(
        build_phase_b_prompt(spec, allow_generator_edit=allow_generator_edit), encoding="utf-8"
    )
    (out_dir / "task.toml").write_text(
        f'version = "1.0"\n\n[metadata]\nrun_id = "{spec.run_id}"\nallow_generator_edit = {str(allow_generator_edit).lower()}\n',
        encoding="utf-8",
    )
    (tests_dir / "test.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'python3 -m gamegym.cli grade-harbor --submission /workspace/final_submission.json '
        '--locked-game /tests/locked_game --heldout /tests/heldout_test.jsonl '
        '--out /logs/verifier/reward.txt\n',
        encoding="utf-8",
    )
    return out_dir
