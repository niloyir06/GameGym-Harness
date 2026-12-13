"""Subprocess CLI agent runners: claude-cli, codex-cli, gemini-cli, custom, and antigravity/manual."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from gamegym.runners.base import AgentRunner, RunnerConfig, RunnerResult
from gamegym.schemas.submission import utc_now_iso


def _kill_pg(proc: subprocess.Popen[str]) -> None:
    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _run_subprocess_agent(
    cmd: list[str] | str,
    sandbox_dir: Path,
    task_prompt: str,
    trace_path: Path,
    cfg: RunnerConfig,
    shell: bool = False,
    stdin_prompt: bool = True,
) -> RunnerResult:
    """Run a CLI agent with live streaming into `trace_path` and process-group teardown on timeout."""
    t0 = time.time()
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    (sandbox_dir / "TASK.md").write_text(task_prompt, encoding="utf-8")
    env = {**os.environ, **cfg.extra_env}

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_prompt else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=shell,
        cwd=str(sandbox_dir),
        env=env,
        text=True,
        errors="replace",
        start_new_session=(os.name != "nt"),
    )
    if stdin_prompt and proc.stdin is not None:
        try:
            proc.stdin.write(task_prompt)
            proc.stdin.close()
        except BrokenPipeError:
            pass

    write_lock = threading.Lock()
    tail_chunks: list[str] = []

    def _pump_stdout() -> None:
        assert proc.stdout is not None
        with open(trace_path, "a", encoding="utf-8") as fh:
            for line in proc.stdout:
                with write_lock:
                    fh.write(line)
                    fh.flush()
                    tail_chunks.append(line)
                    if len(tail_chunks) > 40:
                        tail_chunks.pop(0)

    def _pump_stderr() -> None:
        assert proc.stderr is not None
        with open(trace_path, "a", encoding="utf-8") as fh:
            for line in proc.stderr:
                with write_lock:
                    fh.write(json.dumps({"ts": utc_now_iso(), "event": "stderr", "text": line.rstrip("\n")}) + "\n")
                    fh.flush()

    t_out = threading.Thread(target=_pump_stdout, daemon=True)
    t_err = threading.Thread(target=_pump_stderr, daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    try:
        proc.wait(timeout=cfg.max_minutes * 60)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_pg(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    finally:
        # Clean up any leftover background children in the process group
        _kill_pg(proc)
        t_out.join(timeout=5)
        t_err.join(timeout=5)

    if timed_out:
        with open(trace_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": utc_now_iso(), "event": "timeout", "max_minutes": cfg.max_minutes}) + "\n")

    final_tail = "".join(tail_chunks)[-2000:]
    return RunnerResult(
        ok=(not timed_out and proc.returncode == 0),
        wall_sec=time.time() - t0,
        final_message=final_tail,
        error=(
            f"Runner timed out after {cfg.max_minutes} min (trace preserved)"
            if timed_out
            else (None if proc.returncode == 0 else f"Runner exited with code {proc.returncode}")
        ),
    )


class ClaudeCliRunner(AgentRunner):
    """Headless Claude Code CLI (`claude -p --output-format stream-json`)."""

    def run(self, sandbox_dir: Path, task_prompt: str, trace_path: Path, cfg: RunnerConfig) -> RunnerResult:
        cmd = [
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            "bypassPermissions",
            "--no-session-persistence",
        ]
        if cfg.model:
            m = cfg.model.split("/", 1)[1] if cfg.model.startswith("anthropic/") else cfg.model
            cmd.extend(["--model", m])
        return _run_subprocess_agent(cmd, sandbox_dir, task_prompt, trace_path, cfg, stdin_prompt=True)


class CodexCliRunner(AgentRunner):
    """Headless OpenAI Codex CLI (`codex exec --json`)."""

    def run(self, sandbox_dir: Path, task_prompt: str, trace_path: Path, cfg: RunnerConfig) -> RunnerResult:
        cmd = ["codex", "exec", "--json", "--full-auto", "-C", str(sandbox_dir)]
        if cfg.model:
            cmd.extend(["-m", cfg.model])
        cmd.append("-")
        return _run_subprocess_agent(cmd, sandbox_dir, task_prompt, trace_path, cfg, stdin_prompt=True)


class GeminiCliRunner(AgentRunner):
    """Headless Gemini CLI (`gemini -p --output-format stream-json`)."""

    def run(self, sandbox_dir: Path, task_prompt: str, trace_path: Path, cfg: RunnerConfig) -> RunnerResult:
        cmd = ["gemini", "-p", task_prompt, "--output-format", "stream-json", "--yolo"]
        if cfg.model:
            cmd.extend(["-m", cfg.model])
        return _run_subprocess_agent(cmd, sandbox_dir, task_prompt, trace_path, cfg, stdin_prompt=False)


class CustomCliRunner(AgentRunner):
    """Arbitrary external CLI runner (`--runner-cmd=...`); receives TASK.md in sandbox_dir."""

    def run(self, sandbox_dir: Path, task_prompt: str, trace_path: Path, cfg: RunnerConfig) -> RunnerResult:
        if not cfg.custom_cmd:
            raise ValueError("custom runner requires `--runner-cmd`")
        return _run_subprocess_agent(cfg.custom_cmd, sandbox_dir, task_prompt, trace_path, cfg, shell=True)


class ManualHandoffRunner(AgentRunner):
    """Materializes isolated sandbox + TASK.md for Antigravity subagent or manual execution."""

    def run(self, sandbox_dir: Path, task_prompt: str, trace_path: Path, cfg: RunnerConfig) -> RunnerResult:
        task_md = sandbox_dir / "TASK.md"
        task_md.write_text(task_prompt, encoding="utf-8")
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with open(trace_path, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "ts": utc_now_iso(),
                        "event": "manual_handoff",
                        "sandbox_dir": str(sandbox_dir),
                        "task_md": str(task_md),
                    }
                )
                + "\n"
            )
        return RunnerResult(
            ok=True,
            wall_sec=0.0,
            final_message=(
                f"Sandbox materialized at {sandbox_dir}. Execute TASK.md with an isolated subagent, "
                f"then re-run `gamegym run` to execute the next phase / gate / grader."
            ),
        )
