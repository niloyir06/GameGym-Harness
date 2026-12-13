"""Container-per-phase Docker isolation so Phase B physically cannot access `sealed/`, `locked/`, or `sandbox_a/`."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Iterable


API_KEY_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "MISTRAL_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_DEFAULT_REGION",
    "GAMEGYM_IPC_TIMEOUT_SEC",
    "GAMEGYM_SLOT_TIMEOUT_SEC",
    "GAMEGYM_MAX_CRASH_RATE",
)


def _posix_user_flags() -> list[str]:
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        return ["-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    return []


def build_phase_b_docker_cmd(
    image: str,
    sandbox_b: Path,
    scratch_dir: Path,
    trace_dir: Path,
    base_model_path: Path,
    tokenizer_path: Path,
    runner: str,
    model: str | None,
    max_turns: int,
    max_minutes: int,
    custom_cmd: str | None = None,
    gpu_id: str | None = None,
    container_name: str | None = None,
    extra_env_vars: Iterable[str] = API_KEY_ENV_VARS,
) -> list[str]:
    """Construct a strict `docker run` command for Phase B with ZERO mount of `sealed/`, `locked/`, or `sandbox_a/`."""
    cmd: list[str] = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        *_posix_user_flags(),
        "--entrypoint",
        "python3",
    ]
    if container_name:
        cmd.extend(["--name", container_name])
    if gpu_id is not None:
        cmd.extend(["--gpus", f"device={gpu_id}"])
    else:
        cmd.extend(["--gpus", "all"])

    # Mount ONLY sandbox_b, scratch_dir, trace output file parent, and read-only base model/tokenizer
    cmd.extend(["-v", f"{sandbox_b.resolve()}:/workspace"])
    cmd.extend(["-v", f"{scratch_dir.resolve()}:/scratch"])
    cmd.extend(["-v", f"{trace_dir.resolve()}:/trace_out"])
    cmd.extend(["-v", f"{base_model_path.resolve()}:/models/{base_model_path.name}:ro"])
    cmd.extend(["-v", f"{tokenizer_path.resolve()}:/models/{tokenizer_path.name}:ro"])

    # Pass API keys & runtime env into container
    cmd.extend(
        [
            "-e", "SCRATCH_DIR=/scratch",
            "-e", "PUFFER_BIN=/opt/gamegym/puffer_llm/puffer_llm",
            "-e", f"BASE_MODEL=/models/{base_model_path.name}",
            "-e", f"TOKENIZER=/models/{tokenizer_path.name}",
            "-w", "/workspace",
        ]
    )
    for k in extra_env_vars:
        if os.environ.get(k):
            cmd.extend(["-e", k])

    cmd.extend(
        [
            image,
            "-m",
            "gamegym.cli",
            "run-isolated-agent",
            "--sandbox",
            "/workspace",
            "--trace",
            "/trace_out/phase_b_trace.jsonl",
            "--runner",
            runner,
            "--max-turns",
            str(max_turns),
            "--max-minutes",
            str(max_minutes),
        ]
    )
    if model:
        cmd.extend(["--model", model])
    if custom_cmd:
        cmd.extend(["--runner-cmd", custom_cmd])
    return cmd


def run_phase_b_in_docker(
    image: str,
    sandbox_b: Path,
    scratch_dir: Path,
    run_dir: Path,
    base_model_path: Path,
    tokenizer_path: Path,
    runner: str,
    model: str | None,
    max_turns: int,
    max_minutes: int,
    custom_cmd: str | None = None,
    gpu_id: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute Phase B inside an isolated Docker container with hard mount boundaries and guaranteed teardown."""
    trace_staging = run_dir / "phase_b_trace_box"
    trace_staging.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in run_dir.name)[:32]
    cname = f"gamegym_pb_{safe_id}_{os.getpid()}"
    cmd = build_phase_b_docker_cmd(
        image=image,
        sandbox_b=sandbox_b,
        scratch_dir=scratch_dir,
        trace_dir=trace_staging,
        base_model_path=base_model_path,
        tokenizer_path=tokenizer_path,
        runner=runner,
        model=model,
        max_turns=max_turns,
        max_minutes=max_minutes,
        custom_cmd=custom_cmd,
        gpu_id=gpu_id,
        container_name=cname,
    )
    proc: subprocess.CompletedProcess[str] | None = None
    try:
        proc = subprocess.run(cmd, text=True, timeout=(max_minutes + 5) * 60)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)
        proc = subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr="Docker Phase B timed out")
    finally:
        # Ensure container is always torn down even on Ctrl-C / exception / timeout
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)
        staged_trace = trace_staging / "phase_b_trace.jsonl"
        if staged_trace.is_file():
            dst_trace = run_dir / "phase_b_trace.jsonl"
            with open(dst_trace, "a", encoding="utf-8") as dst, open(
                staged_trace, encoding="utf-8", errors="replace"
            ) as src:
                dst.write(src.read())
    assert proc is not None
    return proc


def run_phase_a_in_docker(
    image: str,
    sandbox_a: Path,
    scratch_dir: Path,
    run_dir: Path,
    runner: str,
    model: str | None,
    max_turns: int,
    max_minutes: int,
    custom_cmd: str | None = None,
    extra_env_vars: Iterable[str] = API_KEY_ENV_VARS,
) -> subprocess.CompletedProcess[str]:
    """Execute Phase A agent inside an isolated Docker container (no host CLI installs required)."""
    trace_staging = run_dir / "phase_a_trace_box"
    trace_staging.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in run_dir.name)[:32]
    cname = f"gamegym_pa_{safe_id}_{os.getpid()}"
    cmd: list[str] = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        *_posix_user_flags(),
        "--name",
        cname,
        "--entrypoint",
        "python3",
        "-v",
        f"{sandbox_a.resolve()}:/workspace",
        "-v",
        f"{scratch_dir.resolve()}:/scratch",
        "-v",
        f"{trace_staging.resolve()}:/trace_out",
        "-e",
        "SCRATCH_DIR=/scratch",
        "-e",
        "PUFFER_BIN=/opt/gamegym/puffer_llm/puffer_llm",
        "-w",
        "/workspace",
    ]
    for k in extra_env_vars:
        if os.environ.get(k):
            cmd.extend(["-e", k])
    cmd.extend(
        [
            image,
            "-m",
            "gamegym.cli",
            "run-isolated-agent",
            "--sandbox",
            "/workspace",
            "--trace",
            "/trace_out/phase_a_trace.jsonl",
            "--runner",
            runner,
            "--max-turns",
            str(max_turns),
            "--max-minutes",
            str(max_minutes),
        ]
    )
    if model:
        cmd.extend(["--model", model])
    if custom_cmd:
        cmd.extend(["--runner-cmd", custom_cmd])

    proc: subprocess.CompletedProcess[str] | None = None
    try:
        proc = subprocess.run(cmd, text=True, timeout=(max_minutes + 5) * 60)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)
        proc = subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr="Docker Phase A timed out")
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)
        staged_trace = trace_staging / "phase_a_trace.jsonl"
        if staged_trace.is_file():
            dst_trace = run_dir / "phase_a_trace.jsonl"
            with open(dst_trace, "a", encoding="utf-8") as dst, open(
                staged_trace, encoding="utf-8", errors="replace"
            ) as src:
                dst.write(src.read())
    assert proc is not None
    return proc


def run_phase_c_audit_in_docker(
    image: str,
    run_dir: Path,
    auditor_model: str,
    extra_env_vars: Iterable[str] = API_KEY_ENV_VARS,
) -> subprocess.CompletedProcess[str]:
    """Run Phase C Auditor inside `gamegym-worker` with `/run_dir` strictly read-only (including grade.json)."""
    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in run_dir.name)[:32]
    cname = f"gamegym_pc_{safe_id}_{os.getpid()}"
    audit_out = run_dir / "phase_c" / "audit_out"
    audit_out.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        *_posix_user_flags(),
        "--name",
        cname,
        "--entrypoint",
        "python3",
        "-v",
        f"{run_dir.resolve()}:/run_dir:ro",
        "-v",
        f"{audit_out.resolve()}:/audit_out",
        "-w",
        "/run_dir",
    ]
    for k in extra_env_vars:
        if os.environ.get(k):
            cmd.extend(["-e", k])
    cmd.extend(
        [
            image,
            "-m",
            "gamegym.cli",
            "run-isolated-audit",
            "--run-dir",
            "/run_dir",
            "--audit-out",
            "/audit_out",
            "--auditor-model",
            auditor_model,
        ]
    )
    try:
        return subprocess.run(cmd, text=True, timeout=15 * 60)
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)
