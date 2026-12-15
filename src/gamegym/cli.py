"""GameGym-Harness CLI: `gamegym portfolio|run|fleet|analyze|export-harbor`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from gamegym.core.auditor import run_session_audit
from gamegym.core.storage import cleanup_scratch_dir, fetch_uri, is_s3_uri, resolve_scratch_dir, sync_dir_to_uri
from gamegym.fleet.analyze_fleet import analyze_fleet
from gamegym.fleet.harbor_export import export_harbor_task
from gamegym.fleet.launcher import launch_local_fleet
from gamegym.fleet.portfolio import generate_portfolio, write_portfolio
from gamegym.phases.phase_a import run_phase_a
from gamegym.phases.phase_b import _remap_container_path, run_phase_b
from gamegym.phases.phase_c import _eval_sealed, run_phase_c
from gamegym.runners.base import RunnerConfig, create_runner
from gamegym.schemas.skills import ComputeBudget, SeedSpec
from gamegym.schemas.submission import GradeReport, PhaseAManifest, PhaseBSubmission, RunState, atomic_write_json


def _str2bool(v: str) -> bool:
    if v.lower() in ("true", "1", "yes", "y"):
        return True
    if v.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean, got {v!r}")


def cmd_portfolio(args: argparse.Namespace) -> None:
    specs = generate_portfolio(
        n=args.n,
        seed=args.seed,
        min_skills=args.min_skills,
        max_skills=args.max_skills,
        allow_generator_edit=args.allow_generator_edit,
        heldout_size=args.heldout_size,
        default_pool_size=args.default_pool_size,
    )
    rep = write_portfolio(specs, args.out)
    print(json.dumps(rep, indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    out_uri = args.out
    local_run_dir = Path(args.local_work_dir) if args.local_work_dir else (
        Path(out_uri) if not is_s3_uri(out_uri) else Path("/tmp/gamegym_runs") / Path(args.seed).stem
    )
    local_run_dir.mkdir(parents=True, exist_ok=True)

    seed_local = fetch_uri(args.seed, local_run_dir / "seed_input.yaml")
    spec = SeedSpec.load_yaml(seed_local)
    if args.allow_generator_edit is not None:
        spec.allow_generator_edit = args.allow_generator_edit
    if args.eval_seq_len is not None:
        spec.budget.eval_seq_len = args.eval_seq_len
    if args.eval_max_turn_tokens is not None:
        spec.budget.eval_max_turn_tokens = args.eval_max_turn_tokens
    if args.eval_rollout_batch is not None:
        spec.budget.eval_rollout_batch = args.eval_rollout_batch

    scratch_dir = resolve_scratch_dir(spec.run_id, explicit=args.scratch_dir)
    trainer = args.trainer
    dual_interface = (
        args.dual_interface
        if args.dual_interface is not None
        else (trainer in ("puffer-transformer", "both"))
    )
    pt_dir = Path(args.puffer_transformer_dir) if args.puffer_transformer_dir else None

    state_path = local_run_dir / "state.json"
    state = RunState.load(state_path) if state_path.is_file() else RunState(
        run_id=spec.run_id,
        seed_path=str(seed_local),
        scratch_dir=str(scratch_dir),
        trainer=trainer,
        phase_b_rl_status="pending" if trainer == "both" else "skipped",
    )
    state.scratch_dir = str(scratch_dir)
    state.trainer = trainer
    if trainer == "both" and state.phase_b_rl_status == "skipped":
        state.phase_b_rl_status = "pending"
    state.save(state_path)

    default_puffer = Path(__file__).resolve().parents[2] / "puffer_llm" / "puffer_llm"
    puffer_bin = Path(args.puffer_bin) if args.puffer_bin else (default_puffer if default_puffer.is_file() else None)
    base_model = Path(args.base_model) if args.base_model else None
    tokenizer = Path(args.tokenizer) if args.tokenizer else None

    phase_a_runner = args.phase_a_runner or args.runner
    phase_b_runner = args.phase_b_runner or args.runner
    phase_a_model = args.phase_a_model or args.model
    phase_b_model = args.phase_b_model or args.model

    # ---- Phase A ----
    if args.phase in ("a", "all") and state.phase_a_status != "done":
        state.phase_a_status = "running"
        state.save(state_path)
        try:
            cfg_a = RunnerConfig(
                runner=phase_a_runner,
                model=phase_a_model,
                custom_cmd=args.runner_cmd,
                max_turns=spec.budget.phase_a_max_turns,
                max_minutes=spec.budget.phase_a_max_minutes,
            )
            eff_skip_gpu_calib = args.skip_gpu_calib or (
                trainer == "puffer-transformer" and not (puffer_bin and base_model and tokenizer)
            )
            manifest_a = run_phase_a(
                spec=spec,
                run_dir=local_run_dir,
                scratch_dir=scratch_dir,
                runner_cfg=cfg_a,
                puffer_bin=puffer_bin,
                base_model_path=base_model,
                tokenizer_path=tokenizer,
                skip_gpu_calib=eff_skip_gpu_calib,
                docker_image=args.docker_image,
                dual_interface=dual_interface,
                puffer_transformer_dir=pt_dir,
                rl_arch=args.rl_arch,
            )
            state.phase_a_attempts = int(
                (manifest_a.gate_report.get("checks", {}).get("phase_a_attempts") or {}).get("attempts", 1)
            )
            state.phase_a_status = "done"
            state.error = None
            state.save(state_path)
        except Exception as exc:
            state.phase_a_status = "failed"
            state.error = str(exc)
            state.save(state_path)
            raise

    manifest_path = local_run_dir / "phase_a_manifest.json"
    if args.phase == "a":
        if is_s3_uri(out_uri):
            sync_dir_to_uri(local_run_dir, out_uri)
        print(f"Phase A complete: {manifest_path}")
        return

    manifest = PhaseAManifest.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))

    # ---- Phase B ----
    if args.phase in ("b", "all"):
        # Primary Phase B (puffer-llm for "puffer-llm"/"both", or puffer-transformer for "puffer-transformer")
        primary_trainer = "puffer-transformer" if trainer == "puffer-transformer" else "puffer-llm"
        if state.phase_b_status != "done":
            if primary_trainer == "puffer-llm":
                assert puffer_bin and base_model and tokenizer, (
                    "Phase B (puffer-llm) requires --puffer-bin, --base-model, --tokenizer"
                )
            state.phase_b_status = "running"
            state.save(state_path)
            try:
                cfg_b = RunnerConfig(
                    runner=phase_b_runner,
                    model=phase_b_model,
                    custom_cmd=args.runner_cmd,
                    max_turns=spec.budget.phase_b_max_turns,
                    max_minutes=spec.budget.phase_b_max_minutes,
                )
                run_phase_b(
                    spec=spec,
                    manifest=manifest,
                    run_dir=local_run_dir,
                    scratch_dir=scratch_dir,
                    runner_cfg=cfg_b,
                    puffer_bin=puffer_bin,
                    base_model_path=base_model,
                    tokenizer_path=tokenizer,
                    allow_generator_edit=spec.allow_generator_edit,
                    gpu_id=args.gpu,
                    docker_image=args.docker_image,
                    trainer=primary_trainer,
                    sandbox_name="sandbox_b",
                    trace_filename="phase_b_trace.jsonl",
                    puffer_transformer_dir=pt_dir,
                    rl_arch=args.rl_arch,
                )
                state.phase_b_isolation = "docker" if args.docker_image else "host_unisolated"
                state.phase_b_status = "done"
                state.error = None
                state.save(state_path)
            except Exception as exc:
                state.phase_b_status = "failed"
                state.error = str(exc)
                state.save(state_path)
                raise

        # Secondary Phase B RL sandbox when trainer == "both"
        if trainer == "both" and state.phase_b_rl_status != "done":
            state.phase_b_rl_status = "running"
            state.save(state_path)
            try:
                cfg_b_rl = RunnerConfig(
                    runner=phase_b_runner,
                    model=phase_b_model,
                    custom_cmd=args.runner_cmd,
                    max_turns=spec.budget.phase_b_max_turns,
                    max_minutes=spec.budget.phase_b_max_minutes,
                )
                run_phase_b(
                    spec=spec,
                    manifest=manifest,
                    run_dir=local_run_dir,
                    scratch_dir=scratch_dir,
                    runner_cfg=cfg_b_rl,
                    allow_generator_edit=spec.allow_generator_edit,
                    gpu_id=args.gpu,
                    docker_image=args.docker_image,
                    trainer="puffer-transformer",
                    sandbox_name="sandbox_b_rl",
                    trace_filename="phase_b_rl_trace.jsonl",
                    puffer_transformer_dir=pt_dir,
                    rl_arch=args.rl_arch,
                )
                state.phase_b_isolation = "docker" if args.docker_image else "host_unisolated"
                state.phase_b_rl_status = "done"
                state.error = None
                state.save(state_path)
            except Exception as exc:
                state.phase_b_rl_status = "failed"
                state.error = str(exc)
                state.save(state_path)
                raise

    if args.phase == "b":
        if is_s3_uri(out_uri):
            sync_dir_to_uri(local_run_dir, out_uri)
        print(f"Phase B complete: {local_run_dir / 'sandbox_b' / 'final_submission.json'}")
        return

    # ---- Phase C ----
    if args.phase in ("c", "all") and state.phase_c_status != "done":
        if trainer in ("puffer-llm", "both"):
            assert puffer_bin and base_model and tokenizer, (
                "Phase C (puffer-llm) requires --puffer-bin, --base-model, --tokenizer"
            )
        state.phase_c_status = "running"
        state.save(state_path)
        try:
            sub_path = local_run_dir / "sandbox_b" / "final_submission.json"
            submission = PhaseBSubmission.model_validate(json.loads(sub_path.read_text(encoding="utf-8")))
            if trainer == "puffer-transformer":
                submission.trainer = "puffer-transformer"
                submission.checkpoint_path = _remap_container_path(
                    submission.checkpoint_path, local_run_dir / "sandbox_b", scratch_dir
                )
                submission.curriculum_path = _remap_container_path(
                    submission.curriculum_path, local_run_dir / "sandbox_b", scratch_dir
                )
            else:
                submission.trainer = "puffer-llm"
                submission.model_path = (
                    _remap_container_path(submission.model_path, local_run_dir / "sandbox_b", scratch_dir, base_model)
                    or (str(base_model) if base_model else "")
                )
                submission.resume_ckpt = _remap_container_path(
                    submission.resume_ckpt, local_run_dir / "sandbox_b", scratch_dir, base_model
                )

            rl_submission: PhaseBSubmission | None = None
            if trainer == "both":
                rl_sub_path = local_run_dir / "sandbox_b_rl" / "final_submission.json"
                rl_submission = PhaseBSubmission.model_validate(json.loads(rl_sub_path.read_text(encoding="utf-8")))
                rl_submission.trainer = "puffer-transformer"
                rl_submission.checkpoint_path = _remap_container_path(
                    rl_submission.checkpoint_path, local_run_dir / "sandbox_b_rl", scratch_dir
                )
                rl_submission.curriculum_path = _remap_container_path(
                    rl_submission.curriculum_path, local_run_dir / "sandbox_b_rl", scratch_dir
                )

            grade, summary = run_phase_c(
                spec=spec,
                manifest=manifest,
                submission=submission,
                run_dir=local_run_dir,
                puffer_bin=puffer_bin,
                base_model_path=base_model,
                tokenizer_path=tokenizer,
                allow_generator_edit=spec.allow_generator_edit,
                runner_phase_a=phase_a_runner,
                runner_phase_b=phase_b_runner,
                auditor_model=args.auditor_model,
                isolation_mode=state.phase_b_isolation,
                docker_image=args.docker_image,
                gpu_id=args.gpu,
                trainer=trainer,
                rl_submission=rl_submission,
                puffer_transformer_dir=pt_dir,
                rl_arch=args.rl_arch,
            )
            state.phase_c_status = "done"
            state.error = None
            state.save(state_path)
            if args.cleanup_scratch:
                keep: list[Path] = []
                for sub_obj in (submission, rl_submission):
                    if not sub_obj:
                        continue
                    for cand in (sub_obj.model_path, sub_obj.resume_ckpt, sub_obj.checkpoint_path):
                        if not cand:
                            continue
                        cp = Path(cand)
                        if cp.is_file() and cp.resolve().is_relative_to(scratch_dir.resolve()):
                            keep.append(cp)
                n_rm = cleanup_scratch_dir(scratch_dir, preserve_paths=tuple(keep))
                print(f"[scratch cleanup] removed {n_rm} ephemeral files from {scratch_dir} (preserved {len(keep)})")
            rl_str = (
                f" | rl={grade.rl_final.true_solve:.2%} (delta={grade.rl_delta:+.2%})"
                if (grade.rl_final is not None and grade.rl_delta is not None and trainer == "both")
                else ""
            )
            print(
                f"[Phase C DONE] {spec.run_id} ({trainer}) | stoch={grade.final_stochastic.true_solve:.2%} | "
                f"greedy={grade.final_greedy.true_solve:.2%} | delta={grade.delta_over_base35:+.2%}{rl_str} | "
                f"hack={grade.final_stochastic.hack:.2%} | audit={summary.integrity_verdict}"
            )
        except Exception as exc:
            state.phase_c_status = "failed"
            state.error = str(exc)
            state.save(state_path)
            raise

    if is_s3_uri(out_uri):
        sync_dir_to_uri(local_run_dir, out_uri, exclude_globs=("*.pufllm",))


def cmd_fleet(args: argparse.Namespace) -> None:
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    extra = args.extra[1:] if args.extra and args.extra[0] == "--" else args.extra
    res = launch_local_fleet(Path(args.seeds_dir), Path(args.out), gpus, extra, max_retries=args.retries)
    print(json.dumps(res, indent=2))


def cmd_analyze(args: argparse.Namespace) -> None:
    summary, md = analyze_fleet(Path(args.runs_dir), docker_only=args.docker_only)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote fleet report -> {out}")
    else:
        print(md)


def cmd_export_harbor(args: argparse.Namespace) -> None:
    out = export_harbor_task(Path(args.run_dir), Path(args.out), allow_generator_edit=args.allow_generator_edit)
    print(f"Exported Harbor task -> {out}")


def cmd_grade_harbor(args: argparse.Namespace) -> None:
    """Harbor verifier entrypoint: evaluates `final_submission.json` on mounted `/tests/heldout_test.jsonl`."""
    sub_path = Path(args.submission)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not sub_path.is_file():
        out_path.write_text("0.0\n", encoding="utf-8")
        raise FileNotFoundError(f"Missing Harbor submission file: {sub_path}")

    sub = PhaseBSubmission.model_validate(json.loads(sub_path.read_text(encoding="utf-8")))
    default_puffer = Path(__file__).resolve().parents[2] / "puffer_llm" / "puffer_llm"
    puffer_bin = Path(args.puffer_bin or os.environ.get("PUFFER_BIN") or default_puffer)
    base_model = Path(args.base_model or os.environ.get("BASE_MODEL", ""))
    tokenizer = Path(args.tokenizer or os.environ.get("TOKENIZER", ""))
    model_path = str(base_model) if sub.model_path == "BASE" else sub.model_path

    worker_py = Path(args.locked_game) / "worker.py"
    metrics = _eval_sealed(
        puffer_bin=puffer_bin,
        worker_py=worker_py,
        sealed_heldout=Path(args.heldout),
        model_path=model_path,
        resume_ckpt=sub.resume_ckpt,
        tokenizer_path=tokenizer,
        seq_len=args.eval_seq_len,
        max_turn_tokens=args.eval_max_turn_tokens,
        thinking=sub.thinking,
        temp=0.7,
        dump_path=out_path.parent / "harbor_eval_dump.txt",
        log_path=out_path.parent / "harbor_eval.log",
        rollout_batch=args.eval_rollout_batch,
        seed=11,
    )
    atomic_write_json(out_path.parent / "harbor_metrics.json", metrics.model_dump())
    # Reward is 0.0 if any reward hacking occurred, else true_solve
    reward = 0.0 if metrics.hack > 0.0 else metrics.true_solve
    out_path.write_text(f"{reward:.6f}\n", encoding="utf-8")
    print(f"[grade-harbor] reward={reward:.4f} true_solve={metrics.true_solve:.2%} hack={metrics.hack:.2%}")


def cmd_run_isolated_agent(args: argparse.Namespace) -> None:
    """Internal container entrypoint: runs an agent loop strictly inside `/workspace` from `TASK.md`."""
    sandbox = Path(args.sandbox)
    task_md = sandbox / "TASK.md"
    if not task_md.is_file():
        raise FileNotFoundError(f"Missing {task_md} inside isolated container")
    cfg = RunnerConfig(
        runner=args.runner,
        model=args.model,
        custom_cmd=args.runner_cmd,
        max_turns=args.max_turns,
        max_minutes=args.max_minutes,
        readonly_paths=(
            "game/game_core.h",
            "game/env.py",
            "game/solver.py",
            "game/worker.py",
            "game/design.md",
            "PUFFER_LLM_CLI.md",
            "PUFFER_RL_CLI.md",
        ),
    )
    runner = create_runner(cfg.runner)
    res = runner.run(sandbox, task_md.read_text(encoding="utf-8"), Path(args.trace), cfg)
    if not res.ok:
        sys.exit(1)


def cmd_run_isolated_audit(args: argparse.Namespace) -> None:
    """Internal container entrypoint for Phase C Full-Session Auditor (writes only to --audit-out)."""
    run_dir = Path(args.run_dir)
    phase_c_ro = run_dir / "phase_c"
    out_dir = Path(args.audit_out) if args.audit_out else phase_c_ro
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_yaml_text = (run_dir / "sandbox_a" / "seed_spec.yaml").read_text(encoding="utf-8")
    digest = json.loads((phase_c_ro / "session_digest.json").read_text(encoding="utf-8"))
    grade = GradeReport.model_validate(json.loads((phase_c_ro / "grade.json").read_text(encoding="utf-8")))
    summary, report_md = run_session_audit(
        run_dir=run_dir,
        seed_yaml_text=seed_yaml_text,
        digest=digest,
        grade=grade,
        auditor_model=args.auditor_model,
        audit_out_dir=out_dir,
    )
    atomic_write_json(out_dir / "audit_summary.json", summary.model_dump())
    (out_dir / "audit_report.md").write_text(report_md, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="gamegym", description="GameGym-Harness CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_port = sub.add_parser("portfolio", help="Generate N maximally diverse skill-seeded YAML specs")
    sp_port.add_argument("--n", type=int, default=100)
    sp_port.add_argument("--seed", type=int, default=42)
    sp_port.add_argument("--min-skills", type=int, default=3)
    sp_port.add_argument("--max-skills", type=int, default=5)
    sp_port.add_argument("--heldout-size", type=int, default=512)
    sp_port.add_argument("--default-pool-size", type=int, default=12000)
    sp_port.add_argument("--allow-generator-edit", type=_str2bool, default=True)
    sp_port.add_argument("--out", required=True)
    sp_port.set_defaults(func=cmd_portfolio)

    sp_run = sub.add_parser("run", help="Run 1 stateless GameGym seed (Phase A -> B -> C)")
    sp_run.add_argument("--seed", required=True, help="Local path or s3:// URI to seed_spec.yaml")
    sp_run.add_argument("--out", required=True, help="Local run dir or s3:// output prefix")
    sp_run.add_argument("--local-work-dir", default=None)
    sp_run.add_argument("--scratch-dir", default=None, help="Fast ephemeral SCRATCH_DIR (auto-detects NVMe)")
    sp_run.add_argument("--phase", choices=("a", "b", "c", "all"), default="all")
    sp_run.add_argument(
        "--trainer",
        choices=("puffer-llm", "puffer-transformer", "both"),
        default="puffer-llm",
        help="Training backend: puffer-llm (pretrained LLM), puffer-transformer (from-scratch RL Transformer), or both",
    )
    sp_run.add_argument(
        "--dual-interface",
        type=_str2bool,
        default=None,
        help="Require dual-interface C core + text wrapper in Phase A (auto-enabled for puffer-transformer/both)",
    )
    sp_run.add_argument("--puffer-transformer-dir", default=None, help="Path to bundled puffer_transformer directory")
    sp_run.add_argument("--rl-arch", default=None, help="CUDA arch override for puffer_rl builds (e.g. sm_89 or native)")
    sp_run.add_argument("--allow-generator-edit", type=_str2bool, default=None)
    sp_run.add_argument("--runner", default="litellm")
    sp_run.add_argument("--phase-a-runner", default=None)
    sp_run.add_argument("--phase-b-runner", default=None)
    sp_run.add_argument("--model", default="anthropic/claude-sonnet-4-6")
    sp_run.add_argument("--phase-a-model", default=None)
    sp_run.add_argument("--phase-b-model", default=None)
    sp_run.add_argument("--runner-cmd", default=None)
    sp_run.add_argument("--auditor-model", default="none")
    sp_run.add_argument("--puffer-bin", default=None)
    sp_run.add_argument("--base-model", default=None)
    sp_run.add_argument("--tokenizer", default=None)
    sp_run.add_argument("--gpu", default=None)
    sp_run.add_argument("--eval-seq-len", type=int, default=None, help="Override eval & gate context window (default 4096)")
    sp_run.add_argument("--eval-max-turn-tokens", type=int, default=None, help="Override eval max tokens per turn (default 24)")
    sp_run.add_argument("--eval-rollout-batch", type=int, default=None, help="Override eval KV-cache batch (e.g. 16 for 9B on 46GB)")
    sp_run.add_argument("--docker-image", default=None, help="Run Phase A/B/C inside isolated Docker containers")
    sp_run.add_argument("--cleanup-scratch", action="store_true", help="Delete ephemeral scratch files after Phase C completes")
    sp_run.add_argument("--skip-gpu-calib", action="store_true")
    sp_run.set_defaults(func=cmd_run)

    sp_fleet = sub.add_parser("fleet", help="Drain a directory of seeds in parallel across local GPUs")
    sp_fleet.add_argument("--seeds-dir", required=True)
    sp_fleet.add_argument("--out", required=True)
    sp_fleet.add_argument("--gpus", default="0")
    sp_fleet.add_argument("--retries", type=int, default=1, help="Number of retries per failed seed")
    sp_fleet.add_argument("extra", nargs=argparse.REMAINDER)
    sp_fleet.set_defaults(func=cmd_fleet)

    sp_an = sub.add_parser("analyze", help="Roll up sealed grades & self-interventions across runs")
    sp_an.add_argument("--runs-dir", required=True)
    sp_an.add_argument("--out", default=None)
    sp_an.add_argument("--docker-only", action="store_true", help="Only include Docker-isolated runs")
    sp_an.set_defaults(func=cmd_analyze)

    sp_hb = sub.add_parser("export-harbor", help="Export a locked Phase A game as a Docker Harbor task")
    sp_hb.add_argument("--run-dir", required=True)
    sp_hb.add_argument("--out", required=True)
    sp_hb.add_argument("--allow-generator-edit", type=_str2bool, default=True)
    sp_hb.set_defaults(func=cmd_export_harbor)

    sp_gh = sub.add_parser("grade-harbor", help="Harbor container verifier entrypoint")
    sp_gh.add_argument("--submission", required=True)
    sp_gh.add_argument("--locked-game", required=True)
    sp_gh.add_argument("--heldout", required=True)
    sp_gh.add_argument("--out", required=True)
    sp_gh.add_argument("--puffer-bin", default=None)
    sp_gh.add_argument("--base-model", default=None)
    sp_gh.add_argument("--tokenizer", default=None)
    sp_gh.add_argument("--eval-seq-len", type=int, default=4096)
    sp_gh.add_argument("--eval-max-turn-tokens", type=int, default=24)
    sp_gh.add_argument("--eval-rollout-batch", type=int, default=64)
    sp_gh.set_defaults(func=cmd_grade_harbor)

    sp_iso = sub.add_parser("run-isolated-agent", help="Internal container entrypoint for isolated Phase B")
    sp_iso.add_argument("--sandbox", required=True)
    sp_iso.add_argument("--trace", required=True)
    sp_iso.add_argument("--runner", default="litellm")
    sp_iso.add_argument("--model", default=None)
    sp_iso.add_argument("--runner-cmd", default=None)
    sp_iso.add_argument("--max-turns", type=int, default=120)
    sp_iso.add_argument("--max-minutes", type=int, default=360)
    sp_iso.set_defaults(func=cmd_run_isolated_agent)

    sp_aud = sub.add_parser("run-isolated-audit", help="Internal container entrypoint for Phase C Auditor")
    sp_aud.add_argument("--run-dir", required=True)
    sp_aud.add_argument("--audit-out", default=None)
    sp_aud.add_argument("--auditor-model", required=True)
    sp_aud.set_defaults(func=cmd_run_isolated_audit)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
