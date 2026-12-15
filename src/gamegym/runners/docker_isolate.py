"""Container-per-phase Docker isolation (Phase A, Phase B, Phase C) with guaranteed teardown."""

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


def _safe_container_name(prefix: str, run_dir: Path) -> str:
    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in run_dir.name)[:32]
    return f"gamegym_{prefix}_{safe_id}_{os.getpid()}"


def _base_docker_cmd(
    image: str,
    mounts: list[str],
    env_map: dict[str, str],
    workdir: str,
    inner_args: list[str],
    container_name: str | None = None,
    gpu_id: str | None = None,
    use_gpu: bool = False,
    extra_env_vars: Iterable[str] = API_KEY_ENV_VARS,
) -> list[str]:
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
    if use_gpu:
        cmd.extend(["--gpus", f"device={gpu_id}" if gpu_id is not None else "all"])
    for m in mounts:
        cmd.extend(["-v", m])
    for k, v in env_map.items():
        cmd.extend(["-e", f"{k}={v}"])
    for k in extra_env_vars:
        if os.environ.get(k):
            cmd.extend(["-e", k])
    cmd.extend(["-w", workdir, image, "-m", "gamegym.cli", *inner_args])
    return cmd


def _run_docker_with_teardown(
    cmd: list[str],
    container_name: str,
    timeout_sec: int,
    staged_trace: Path | None = None,
    dst_trace: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run container, guarantee `docker rm -f` teardown on timeout/exit, and flush staged trace once."""
    proc: subprocess.CompletedProcess[str] | None = None
    try:
        proc = subprocess.run(cmd, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, text=True)
        proc = subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr=f"Container {container_name} timed out")
    finally:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, text=True)
        if staged_trace and dst_trace and staged_trace.is_file():
            with open(dst_trace, "a", encoding="utf-8") as dst, open(
                staged_trace, encoding="utf-8", errors="replace"
            ) as src:
                dst.write(src.read())
            # Unlink staged trace after flushing so repair retries never duplicate earlier attempts
            try:
                staged_trace.unlink()
            except OSError:
                pass
    assert proc is not None
    return proc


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
    inner = [
        "run-isolated-agent",
        "--sandbox", "/workspace",
        "--trace", "/trace_out/phase_b_trace.jsonl",
        "--runner", runner,
        "--max-turns", str(max_turns),
        "--max-minutes", str(max_minutes),
    ]
    if model:
        inner.extend(["--model", model])
    if custom_cmd:
        inner.extend(["--runner-cmd", custom_cmd])
    return _base_docker_cmd(
        image=image,
        mounts=[
            f"{sandbox_b.resolve()}:/workspace",
            f"{scratch_dir.resolve()}:/scratch",
            f"{trace_dir.resolve()}:/trace_out",
            f"{base_model_path.resolve()}:/models/{base_model_path.name}:ro",
            f"{tokenizer_path.resolve()}:/models/{tokenizer_path.name}:ro",
        ],
        env_map={
            "SCRATCH_DIR": "/scratch",
            "PUFFER_BIN": "/opt/gamegym/puffer_llm/puffer_llm",
            "BASE_MODEL": f"/models/{base_model_path.name}",
            "TOKENIZER": f"/models/{tokenizer_path.name}",
        },
        workdir="/workspace",
        inner_args=inner,
        container_name=container_name,
        gpu_id=gpu_id,
        use_gpu=True,
        extra_env_vars=extra_env_vars,
    )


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
    cname = _safe_container_name("pa", run_dir)
    inner = [
        "run-isolated-agent",
        "--sandbox", "/workspace",
        "--trace", "/trace_out/phase_a_trace.jsonl",
        "--runner", runner,
        "--max-turns", str(max_turns),
        "--max-minutes", str(max_minutes),
    ]
    if model:
        inner.extend(["--model", model])
    if custom_cmd:
        inner.extend(["--runner-cmd", custom_cmd])
    cmd = _base_docker_cmd(
        image=image,
        mounts=[
            f"{sandbox_a.resolve()}:/workspace",
            f"{scratch_dir.resolve()}:/scratch",
            f"{trace_staging.resolve()}:/trace_out",
        ],
        env_map={
            "SCRATCH_DIR": "/scratch",
            "PUFFER_BIN": "/opt/gamegym/puffer_llm/puffer_llm",
        },
        workdir="/workspace",
        inner_args=inner,
        container_name=cname,
        use_gpu=False,
        extra_env_vars=extra_env_vars,
    )
    return _run_docker_with_teardown(
        cmd=cmd,
        container_name=cname,
        timeout_sec=(max_minutes + 5) * 60,
        staged_trace=trace_staging / "phase_a_trace.jsonl",
        dst_trace=run_dir / "phase_a_trace.jsonl",
    )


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
    """Execute Phase B inside an isolated GPU Docker container with hard mount boundaries."""
    trace_staging = run_dir / "phase_b_trace_box"
    trace_staging.mkdir(parents=True, exist_ok=True)
    cname = _safe_container_name("pb", run_dir)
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
    return _run_docker_with_teardown(
        cmd=cmd,
        container_name=cname,
        timeout_sec=(max_minutes + 5) * 60,
        staged_trace=trace_staging / "phase_b_trace.jsonl",
        dst_trace=run_dir / "phase_b_trace.jsonl",
    )


def build_phase_b_rl_docker_cmd(
    image: str,
    sandbox_b: Path,
    scratch_dir: Path,
    trace_dir: Path,
    puffer_rl_bin: Path,
    runner: str,
    model: str | None,
    max_turns: int,
    max_minutes: int,
    trace_filename: str = "phase_b_trace.jsonl",
    custom_cmd: str | None = None,
    gpu_id: str | None = None,
    container_name: str | None = None,
    extra_env_vars: Iterable[str] = API_KEY_ENV_VARS,
) -> list[str]:
    """Construct a strict `docker run` command for Phase B RL Transformer training (ZERO mount of `sealed/` or `sandbox_a/`)."""
    inner = [
        "run-isolated-agent",
        "--sandbox", "/workspace",
        "--trace", f"/trace_out/{trace_filename}",
        "--runner", runner,
        "--max-turns", str(max_turns),
        "--max-minutes", str(max_minutes),
    ]
    if model:
        inner.extend(["--model", model])
    if custom_cmd:
        inner.extend(["--runner-cmd", custom_cmd])
    return _base_docker_cmd(
        image=image,
        mounts=[
            f"{sandbox_b.resolve()}:/workspace",
            f"{scratch_dir.resolve()}:/scratch",
            f"{trace_dir.resolve()}:/trace_out",
            f"{puffer_rl_bin.resolve()}:/opt/gamegym/bin/puffer_rl:ro",
        ],
        env_map={
            "SCRATCH_DIR": "/scratch",
            "PUFFER_RL_BIN": "/opt/gamegym/bin/puffer_rl",
            "PUFFER_CONFIG_DIR": "/opt/gamegym/puffer_transformer/config",
            "PUFFER_TRANSFORMER_DIR": "/opt/gamegym/puffer_transformer",
        },
        workdir="/workspace",
        inner_args=inner,
        container_name=container_name,
        gpu_id=gpu_id,
        use_gpu=True,
        extra_env_vars=extra_env_vars,
    )


def run_phase_b_rl_in_docker(
    image: str,
    sandbox_b: Path,
    scratch_dir: Path,
    run_dir: Path,
    puffer_rl_bin: Path,
    runner: str,
    model: str | None,
    max_turns: int,
    max_minutes: int,
    trace_filename: str = "phase_b_trace.jsonl",
    custom_cmd: str | None = None,
    gpu_id: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute Phase B RL Transformer agent inside an isolated GPU Docker container."""
    trace_staging = run_dir / f"{Path(trace_filename).stem}_box"
    trace_staging.mkdir(parents=True, exist_ok=True)
    cname = _safe_container_name("pbrl", run_dir)
    cmd = build_phase_b_rl_docker_cmd(
        image=image,
        sandbox_b=sandbox_b,
        scratch_dir=scratch_dir,
        trace_dir=trace_staging,
        puffer_rl_bin=puffer_rl_bin,
        runner=runner,
        model=model,
        max_turns=max_turns,
        max_minutes=max_minutes,
        trace_filename=trace_filename,
        custom_cmd=custom_cmd,
        gpu_id=gpu_id,
        container_name=cname,
    )
    return _run_docker_with_teardown(
        cmd=cmd,
        container_name=cname,
        timeout_sec=(max_minutes + 5) * 60,
        staged_trace=trace_staging / trace_filename,
        dst_trace=run_dir / trace_filename,
    )


def run_phase_c_audit_in_docker(
    image: str,
    run_dir: Path,
    auditor_model: str,
    extra_env_vars: Iterable[str] = API_KEY_ENV_VARS,
) -> subprocess.CompletedProcess[str]:
    """Run Phase C Auditor inside `gamegym-worker` with `/run_dir` strictly read-only (including grade.json)."""
    cname = _safe_container_name("pc", run_dir)
    audit_out = run_dir / "phase_c" / "audit_out"
    audit_out.mkdir(parents=True, exist_ok=True)
    cmd = _base_docker_cmd(
        image=image,
        mounts=[
            f"{run_dir.resolve()}:/run_dir:ro",
            f"{audit_out.resolve()}:/audit_out",
        ],
        env_map={},
        workdir="/run_dir",
        inner_args=[
            "run-isolated-audit",
            "--run-dir", "/run_dir",
            "--audit-out", "/audit_out",
            "--auditor-model", auditor_model,
        ],
        container_name=cname,
        use_gpu=False,
        extra_env_vars=extra_env_vars,
    )
    return _run_docker_with_teardown(cmd=cmd, container_name=cname, timeout_sec=15 * 60)
