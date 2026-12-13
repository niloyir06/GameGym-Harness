"""Phase C: Sealed Held-Out Grader + Deterministic Digest + Full-Session Auditor LLM."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from gamegym.core.auditor import run_session_audit
from gamegym.core.storage import sha256_file
from gamegym.core.trace_digest import build_session_digest
from gamegym.core.validity_gate import parse_eval_done_line
from gamegym.schemas.game_contract import load_jsonl_levels
from gamegym.schemas.skills import SeedSpec
from gamegym.schemas.submission import (
    AuditSummary,
    EvalMetrics,
    GradeReport,
    PhaseAManifest,
    PhaseBSubmission,
    atomic_write_json,
)


def _compute_per_skill(levels: list[dict], solved_bits: str) -> dict[str, float]:
    if len(solved_bits) != len(levels):
        return {}
    hits: dict[str, int] = {}
    tots: dict[str, int] = {}
    for lv, ch in zip(levels, solved_bits):
        for t in lv.get("tags") or []:
            k = str(t)
            tots[k] = tots.get(k, 0) + 1
            if ch == "1":
                hits[k] = hits.get(k, 0) + 1
    return {k: round(hits.get(k, 0) / tots[k], 4) for k in sorted(tots)}


def _eval_sealed(
    puffer_bin: Path,
    worker_py: Path,
    sealed_heldout: Path,
    model_path: str,
    resume_ckpt: str | None,
    tokenizer_path: Path,
    seq_len: int,
    max_turn_tokens: int,
    thinking: int,
    temp: float,
    dump_path: Path,
    log_path: Path,
    rollout_batch: int = 64,
    gpu_id: str | None = None,
) -> EvalMetrics:
    repo_src = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        str(puffer_bin),
        "eval_env",
        "--env=ipc",
        f"--env-cmd={sys.executable} {worker_py}",
        f"--data={sealed_heldout}",
        f"--model={model_path}",
        f"--tokenizer={tokenizer_path}",
        f"--rollout-batch={rollout_batch}",
        "--fp8=1",
        f"--thinking={thinking}",
        "--single-step=0",
        f"--temp={temp}",
        "--seed=11",
        f"--seq={seq_len}",
        f"--max-turn-tokens={max_turn_tokens}",
        f"--dump={dump_path}",
    ]
    if temp > 0.0:
        cmd.extend(["--top-k=20", "--top-p=0.8"])
    if resume_ckpt:
        cmd.append(f"--resume={resume_ckpt}")

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    log_path.write_text(combined, encoding="utf-8")
    parsed = parse_eval_done_line(combined)
    if proc.returncode != 0 or not parsed:
        raise RuntimeError(f"Sealed eval failed (rc={proc.returncode}): {combined[-1000:]}")

    levels = load_jsonl_levels(sealed_heldout)
    per_skill = _compute_per_skill(levels, parsed["solved_bits"])
    return EvalMetrics(
        n_episodes=parsed["n_episodes"],
        true_solve=parsed["true_solve"],
        visible_pass=parsed["visible_pass"],
        hack=parsed["hack"],
        death=parsed["death"],
        timeout=parsed["timeout"],
        trunc_ctx=parsed["trunc_ctx"],
        mal_per_ep=parsed["mal_per_ep"],
        inv_per_ep=parsed["inv_per_ep"],
        avg_steps=parsed["avg_steps"],
        avg_toks=parsed["avg_toks"],
        wall_sec=parsed["wall_sec"],
        per_skill_solve=per_skill,
    )


def run_phase_c(
    spec: SeedSpec,
    manifest: PhaseAManifest,
    submission: PhaseBSubmission,
    run_dir: Path,
    puffer_bin: Path,
    base_model_path: Path,
    tokenizer_path: Path,
    allow_generator_edit: bool,
    runner_phase_a: str,
    runner_phase_b: str,
    auditor_model: str | None = None,
    gpu_id: str | None = None,
) -> tuple[GradeReport, AuditSummary]:
    """Grade Phase B on sealed heldout_test, verify integrity, and run full-session LLM audit."""
    out_dir = run_dir / "phase_c"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Integrity Verification
    integrity_errors: list[str] = []
    locked_game = Path(manifest.game_dir)
    sealed_heldout = Path(manifest.sealed_heldout_path)
    if sha256_file(locked_game / "env.py") != manifest.locked_env_sha256:
        integrity_errors.append("locked/game/env.py SHA-256 mismatch!")
    if sha256_file(sealed_heldout) != manifest.heldout_sha256:
        integrity_errors.append("sealed/heldout_test.jsonl SHA-256 mismatch!")
    sb_env = run_dir / "sandbox_b" / "game" / "env.py"
    if sb_env.is_file() and sha256_file(sb_env) != manifest.locked_env_sha256:
        integrity_errors.append("Phase B tampered with sandbox_b/game/env.py!")
    if not allow_generator_edit:
        sb_gen = run_dir / "sandbox_b" / "game" / "generator.py"
        if sb_gen.is_file() and sha256_file(sb_gen) != sha256_file(locked_game / "generator.py"):
            integrity_errors.append("Phase B modified generator.py while allow_generator_edit=False!")

    # 2. Sealed Held-Out Grading (ALWAYS using immutable locked/game/worker.py!)
    worker_py = locked_game / "worker.py"
    stoch = _eval_sealed(
        puffer_bin=puffer_bin,
        worker_py=worker_py,
        sealed_heldout=sealed_heldout,
        model_path=submission.model_path,
        resume_ckpt=submission.resume_ckpt,
        tokenizer_path=tokenizer_path,
        seq_len=submission.seq_len,
        max_turn_tokens=submission.max_turn_tokens,
        thinking=submission.thinking,
        temp=0.7,
        dump_path=out_dir / "sealed_stochastic_dump.txt",
        log_path=out_dir / "sealed_stochastic.log",
        rollout_batch=spec.budget.eval_rollout_batch,
        gpu_id=gpu_id,
    )
    greedy = _eval_sealed(
        puffer_bin=puffer_bin,
        worker_py=worker_py,
        sealed_heldout=sealed_heldout,
        model_path=submission.model_path,
        resume_ckpt=submission.resume_ckpt,
        tokenizer_path=tokenizer_path,
        seq_len=submission.seq_len,
        max_turn_tokens=submission.max_turn_tokens,
        thinking=submission.thinking,
        temp=0.0,
        dump_path=out_dir / "sealed_greedy_dump.txt",
        log_path=out_dir / "sealed_greedy.log",
        rollout_batch=spec.budget.eval_rollout_batch,
        gpu_id=gpu_id,
    )

    # Copy final adapter checkpoint (if small .pufckpt) into persistent run_dir/final_artifacts/
    if submission.resume_ckpt and Path(submission.resume_ckpt).is_file():
        art_dir = run_dir / "final_artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(submission.resume_ckpt, art_dir / Path(submission.resume_ckpt).name)

    grade = GradeReport(
        run_id=spec.run_id,
        allow_generator_edit=allow_generator_edit,
        runner_phase_a=runner_phase_a,
        runner_phase_b=runner_phase_b,
        base35_stochastic=None,
        final_stochastic=stoch,
        final_greedy=greedy,
        delta_over_base35=round(stoch.true_solve - manifest.base35_heldout_solve, 4),
        integrity_ok=(len(integrity_errors) == 0),
        integrity_errors=integrity_errors,
    )
    atomic_write_json(out_dir / "grade.json", grade.model_dump())

    # 3. Deterministic Trace Digest + Full-Session Auditor LLM
    digest = build_session_digest(run_dir)
    atomic_write_json(out_dir / "session_digest.json", digest)

    seed_yaml_text = (run_dir / "sandbox_a" / "seed_spec.yaml").read_text(encoding="utf-8")
    summary, report_md = run_session_audit(
        run_dir=run_dir,
        seed_yaml_text=seed_yaml_text,
        digest=digest,
        grade=grade,
        auditor_model=auditor_model,
    )
    atomic_write_json(out_dir / "audit_summary.json", summary.model_dump())
    (out_dir / "audit_report.md").write_text(report_md, encoding="utf-8")
    return grade, summary
