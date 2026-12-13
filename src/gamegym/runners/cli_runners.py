"""Subprocess CLI agent runners: claude-cli, codex-cli, gemini-cli, custom, and antigravity/manual."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from gamegym.runners.base import AgentRunner, RunnerConfig, RunnerResult
from gamegym.schemas.submission import utc_now_iso


def _run_subprocess_agent(
    cmd: list[str] | str,
    sandbox_dir: Path,
    task_prompt: str,
    trace_path: Path,
    cfg: RunnerConfig,
    shell: bool = False,
    stdin_prompt: bool = True,
) -> RunnerResult:
    t0 = time.time()
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    (sandbox_dir / "TASK.md").write_text(task_prompt, encoding="utf-8")
    env = {**os.environ, **cfg.extra_env}

    proc = subprocess.run(
        cmd,
        input=task_prompt if stdin_prompt else None,
        shell=shell,
        cwd=str(sandbox_dir),
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=cfg.max_minutes * 60,
    )
    # Persist full raw stdout stream (already JSONL for claude/codex/gemini --output-format stream-json / --json)
    with open(trace_path, "a", encoding="utf-8") as fh:
        if proc.stdout:
            fh.write(proc.stdout)
            if not proc.stdout.endswith("\n"):
                fh.write("\n")
        if proc.stderr:
            fh.write(
                json.dumps({"ts": utc_now_iso(), "event": "stderr", "text": proc.stderr[-8000:]}) + "\n"
            )
    return RunnerResult(
        ok=(proc.returncode == 0),
        wall_sec=time.time() - t0,
        final_message=(proc.stdout or "")[-2000:],
        error=None if proc.returncode == 0 else f"Runner exited with code {proc.returncode}",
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
            cmd.extend(["--model", cfg.model])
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
