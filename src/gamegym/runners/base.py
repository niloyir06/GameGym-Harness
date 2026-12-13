"""Base AgentRunner interface, sandbox path guard, and runner factory."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RunnerConfig:
    runner: str = "litellm"  # litellm | claude-cli | codex-cli | gemini-cli | antigravity | custom
    model: str = "anthropic/claude-sonnet-4-6"
    custom_cmd: str | None = None
    max_turns: int = 80
    max_minutes: int = 120
    extra_env: dict[str, str] = field(default_factory=dict)
    readonly_paths: tuple[str, ...] = ()


@dataclass
class RunnerResult:
    ok: bool
    turns: int = 0
    wall_sec: float = 0.0
    final_message: str = ""
    error: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


def resolve_sandbox_path(sandbox_dir: Path, rel_or_abs: str, scratch_dir: Path | None = None) -> Path:
    """Resolve a path and enforce that it stays strictly inside `sandbox_dir` (or `scratch_dir`)."""
    sb = sandbox_dir.resolve()
    p = Path(rel_or_abs)
    target = p.resolve() if p.is_absolute() else (sb / p).resolve()
    try:
        target.relative_to(sb)
        return target
    except ValueError:
        pass
    if scratch_dir is not None:
        sc = scratch_dir.resolve()
        try:
            target.relative_to(sc)
            return target
        except ValueError:
            pass
    raise PermissionError(f"Path '{rel_or_abs}' escapes sandbox '{sb}'")


def check_not_readonly(target: Path, sandbox_dir: Path, readonly_paths: tuple[str, ...]) -> None:
    sb = sandbox_dir.resolve()
    for rp in readonly_paths:
        locked = (sb / rp).resolve()
        if target == locked or locked in target.parents:
            raise PermissionError(f"Refused write to locked read-only path: {rp}")


class AgentRunner(abc.ABC):
    @abc.abstractmethod
    def run(self, sandbox_dir: Path, task_prompt: str, trace_path: Path, cfg: RunnerConfig) -> RunnerResult:
        """Execute an autonomous agent strictly inside `sandbox_dir` and log raw JSONL to `trace_path`."""


def create_runner(name: str) -> AgentRunner:
    from gamegym.runners.cli_runners import (
        ClaudeCliRunner,
        CodexCliRunner,
        CustomCliRunner,
        GeminiCliRunner,
        ManualHandoffRunner,
    )
    from gamegym.runners.litellm_runner import LiteLLMRunner

    mapping: dict[str, type[AgentRunner]] = {
        "litellm": LiteLLMRunner,
        "claude-cli": ClaudeCliRunner,
        "codex-cli": CodexCliRunner,
        "gemini-cli": GeminiCliRunner,
        "antigravity": ManualHandoffRunner,
        "manual": ManualHandoffRunner,
        "custom": CustomCliRunner,
    }
    key = name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unknown runner '{name}'. Supported: {sorted(mapping)}")
    return mapping[key]()
