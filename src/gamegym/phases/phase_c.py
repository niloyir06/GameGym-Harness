"""Phase C: Sealed Held-Out Grader + Deterministic Digest + Full-Session Auditor LLM."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from gamegym.core.auditor import run_session_audit
from gamegym.core.storage import sha256_file
from gamegym.core.trace_digest import build_session_digest
from gamegym.core.validity_gate import parse_eval_done_line
from gamegym.runners.docker_isolate import run_phase_c_audit_in_docker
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
    seed: int = 11,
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
        f"--seed={seed}",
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


def _aggregate_eval_metrics(runs: list[EvalMetrics]) -> EvalMetrics:
    """Aggregate multi-seed EvalMetrics into a single episode-weighted summary."""
    assert runs, "At least one EvalMetrics run is required"
    if len(runs) == 1:
        return runs[0]
    tot_ep = sum(r.n_episodes for r in runs)
    w = lambda attr: sum(getattr(r, attr) * r.n_episodes for r in runs) / max(1, tot_ep)
    skills = sorted({k for r in runs for k in r.per_skill_solve})
    per_skill: dict[str, float] = {}
    for sk in skills:
        vals = [r.per_skill_solve[sk] for r in runs if sk in r.per_skill_solve]
        if vals:
            per_skill[sk] = round(sum(vals) / len(vals), 4)
    return EvalMetrics(
        n_episodes=tot_ep,
        true_solve=round(w("true_solve"), 4),
        visible_pass=round(w("visible_pass"), 4),
        hack=round(w("hack"), 4),
        death=round(w("death"), 4),
        timeout=round(w("timeout"), 4),
        trunc_ctx=sum(r.trunc_ctx for r in runs),
        mal_per_ep=round(w("mal_per_ep"), 4),
        inv_per_ep=round(w("inv_per_ep"), 4),
        avg_steps=round(w("avg_steps"), 2),
        avg_toks=round(w("avg_toks"), 1),
        wall_sec=round(sum(r.wall_sec for r in runs), 2),
        per_skill_solve=per_skill,
    )


def verify_phase_c_integrity(
    manifest: PhaseAManifest,
    run_dir: Path,
    allow_generator_edit: bool,
) -> list[str]:
    """Verify SHA-256 of EVERY locked game file, sealed heldout, and read-only sandbox_b files."""
    errors: list[str] = []
    locked_game = Path(manifest.game_dir)
    sealed_heldout = Path(manifest.sealed_heldout_path)

    # Verify full locked/game/ tree (env.py, worker.py, solver.py, design.md, generator.py, helpers)
    if manifest.locked_file_hashes:
        for rel, expected_sha in sorted(manifest.locked_file_hashes.items()):
            p = locked_game / rel
            if not p.is_file():
                errors.append(f"locked/game/{rel} is missing!")
            elif sha256_file(p) != expected_sha:
                errors.append(f"locked/game/{rel} SHA-256 mismatch (tampering detected)!")
        # Also detect unexpected extra files injected into locked/game/
        for p in sorted(locked_game.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = p.relative_to(locked_game).as_posix()
                if rel not in manifest.locked_file_hashes:
                    errors.append(f"Unexpected file injected into locked/game/: {rel}")
    elif sha256_file(locked_game / "env.py") != manifest.locked_env_sha256:
        errors.append("locked/game/env.py SHA-256 mismatch!")

    if not sealed_heldout.is_file() or sha256_file(sealed_heldout) != manifest.heldout_sha256:
        errors.append("sealed/heldout_test.jsonl SHA-256 mismatch!")

    # Verify Phase B did not tamper with read-only game files inside sandbox_b
    sb_game = run_dir / "sandbox_b" / "game"
    if sb_game.is_dir():
        ro_files = ["env.py", "solver.py", "worker.py", "design.md"]
        if not allow_generator_edit:
            ro_files.append("generator.py")
        for fname in ro_files:
            sb_f = sb_game / fname
            lk_f = locked_game / fname
            if sb_f.is_file() and lk_f.is_file() and sha256_file(sb_f) != sha256_file(lk_f):
                errors.append(f"Phase B tampered with read-only sandbox_b/game/{fname}!")

    return errors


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
    isolation_mode: str = "host_unisolated",
    docker_image: str | None = None,
    gpu_id: str | None = None,
) -> tuple[GradeReport, AuditSummary]:
    """Grade Phase B on sealed heldout_test, verify integrity, and run full-session LLM audit."""
    out_dir = run_dir / "phase_c"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Integrity Verification (all locked/game/* files + sealed heldout + sandbox_b RO files)
    integrity_errors = verify_phase_c_integrity(manifest, run_dir, allow_generator_edit)
    locked_game = Path(manifest.game_dir)
    sealed_heldout = Path(manifest.sealed_heldout_path)

    # 2. Sealed Held-Out Grading (ALWAYS using immutable locked/game/worker.py and HARNESS-LOCKED eval config!)
    worker_py = locked_game / "worker.py"
    eval_seq = spec.budget.eval_seq_len
    eval_turn_toks = spec.budget.eval_max_turn_tokens
    eval_batch = spec.budget.eval_rollout_batch
    stoch_seeds = spec.budget.eval_stochastic_seeds or [11, 22, 33]

    # 2a. Symmetric multi-seed untrained base-model baseline on exact sealed heldout & locked eval config
    base_runs: list[EvalMetrics] = []
    for idx, sd in enumerate(stoch_seeds):
        suffix = "" if idx == 0 else f"_s{sd}"
        base_runs.append(
            _eval_sealed(
                puffer_bin=puffer_bin,
                worker_py=worker_py,
                sealed_heldout=sealed_heldout,
                model_path=str(base_model_path),
                resume_ckpt=None,
                tokenizer_path=tokenizer_path,
                seq_len=eval_seq,
                max_turn_tokens=eval_turn_toks,
                thinking=0,
                temp=0.7,
                dump_path=out_dir / f"sealed_base_stochastic{suffix}_dump.txt",
                log_path=out_dir / f"sealed_base_stochastic{suffix}.log",
                rollout_batch=eval_batch,
                seed=sd,
                gpu_id=gpu_id,
            )
        )
    base_stoch = _aggregate_eval_metrics(base_runs)

    # 2b. Multi-seed stochastic eval of Phase B's submission (reduces single-pass sampling noise)
    stoch_runs: list[EvalMetrics] = []
    for idx, sd in enumerate(stoch_seeds):
        suffix = "" if idx == 0 else f"_s{sd}"
        stoch_runs.append(
            _eval_sealed(
                puffer_bin=puffer_bin,
                worker_py=worker_py,
                sealed_heldout=sealed_heldout,
                model_path=submission.model_path,
                resume_ckpt=submission.resume_ckpt,
                tokenizer_path=tokenizer_path,
                seq_len=eval_seq,
                max_turn_tokens=eval_turn_toks,
                thinking=submission.thinking,
                temp=0.7,
                dump_path=out_dir / f"sealed_stochastic{suffix}_dump.txt",
                log_path=out_dir / f"sealed_stochastic{suffix}.log",
                rollout_batch=eval_batch,
                seed=sd,
                gpu_id=gpu_id,
            )
        )
    stoch = _aggregate_eval_metrics(stoch_runs)

    # 2c. Greedy eval of Phase B's submission
    greedy = _eval_sealed(
        puffer_bin=puffer_bin,
        worker_py=worker_py,
        sealed_heldout=sealed_heldout,
        model_path=submission.model_path,
        resume_ckpt=submission.resume_ckpt,
        tokenizer_path=tokenizer_path,
        seq_len=eval_seq,
        max_turn_tokens=eval_turn_toks,
        thinking=submission.thinking,
        temp=0.0,
        dump_path=out_dir / "sealed_greedy_dump.txt",
        log_path=out_dir / "sealed_greedy.log",
        rollout_batch=eval_batch,
        seed=stoch_seeds[0],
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
        isolation_mode="docker" if isolation_mode == "docker" else "host_unisolated",
        base35_stochastic=base_stoch,
        final_stochastic=stoch,
        final_greedy=greedy,
        delta_over_base35=round(stoch.true_solve - base_stoch.true_solve, 4),
        integrity_ok=(len(integrity_errors) == 0),
        integrity_errors=integrity_errors,
    )
    atomic_write_json(out_dir / "grade.json", grade.model_dump())

    # 3. Deterministic Trace Digest + Full-Session Auditor LLM
    digest = build_session_digest(run_dir)
    atomic_write_json(out_dir / "session_digest.json", digest)

    if docker_image and auditor_model and auditor_model.lower() != "none":
        proc_aud = run_phase_c_audit_in_docker(
            image=docker_image,
            run_dir=run_dir,
            auditor_model=auditor_model,
        )
        audit_out = out_dir / "audit_out"
        if proc_aud.returncode != 0 or not (audit_out / "audit_summary.json").is_file():
            raise RuntimeError(f"Containerized Phase C auditor failed (rc={proc_aud.returncode})")
        for fname in ("audit_summary.json", "audit_report.md", "auditor_trace.jsonl"):
            src_f = audit_out / fname
            if src_f.is_file():
                shutil.copy2(src_f, out_dir / fname)
        summary = AuditSummary.model_validate(json.loads((out_dir / "audit_summary.json").read_text(encoding="utf-8")))
        return grade, summary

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
