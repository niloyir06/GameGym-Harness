"""Neutral 5-tool LiteLLM API agent loop (100+ providers, N=100..1000 parallel ready)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from gamegym.runners.base import (
    AgentRunner,
    RunnerConfig,
    RunnerResult,
    check_not_readonly,
    resolve_sandbox_path,
)
from gamegym.schemas.submission import utc_now_iso

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash/shell command inside the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer", "default": 1800},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file inside the workspace or SCRATCH_DIR.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 400},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 text file inside the workspace or SCRATCH_DIR.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact `target` text with `replacement` in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files recursively under a relative path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "default": "."}},
            },
        },
    },
]


def _truncate(text: str, limit: int = 16000) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n... [truncated {len(text) - limit} chars] ...\n" + text[-half:]


def _kill_pgid(pgid: int) -> None:
    if os.name == "nt" or pgid <= 0:
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a subprocess and its entire process group so timed-out jobs don't survive."""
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


def _compact_messages(messages: list[dict[str, Any]], max_total_chars: int = 240_000, keep_recent: int = 24) -> None:
    """Compact older tool outputs in-place when history exceeds `max_total_chars`, preserving tool_call_id pairing."""
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= max_total_chars or len(messages) <= keep_recent + 2:
        return
    cutoff = len(messages) - keep_recent
    for idx in range(2, cutoff):
        m = messages[idx]
        if m.get("role") == "tool":
            c = str(m.get("content") or "")
            if len(c) > 400:
                m["content"] = c[:180] + f"\n... [compacted {len(c) - 360} chars] ...\n" + c[-180:]
        elif m.get("role") == "assistant":
            c = str(m.get("content") or "")
            if len(c) > 800:
                m["content"] = c[:400] + "\n... [compacted] ...\n" + c[-300:]


class LiteLLMRunner(AgentRunner):
    """Minimal neutral tool-use loop over `litellm.completion` with raw JSONL tracing."""

    def run(self, sandbox_dir: Path, task_prompt: str, trace_path: Path, cfg: RunnerConfig) -> RunnerResult:
        import litellm  # optional `[litellm]`

        t0 = time.time()
        deadline = t0 + cfg.max_minutes * 60.0
        scratch = Path(cfg.extra_env["SCRATCH_DIR"]) if cfg.extra_env.get("SCRATCH_DIR") else None
        env = {**os.environ, **cfg.extra_env}

        trace_path.parent.mkdir(parents=True, exist_ok=True)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous software & ML engineer working strictly inside the current workspace directory. "
                    "Use the provided tools (`bash`, `read_file`, `write_file`, `edit_file`, `list_files`) to complete the task. "
                    "When you have finished and verified all deliverables, reply with a concise final summary and no tool calls."
                ),
            },
            {"role": "user", "content": task_prompt},
        ]

        tokens_in = 0
        tokens_out = 0
        cost_usd = 0.0
        final_msg = ""
        active_pgids: set[int] = set()

        def log_event(ev: dict[str, Any]) -> None:
            ev.setdefault("ts", utc_now_iso())
            with open(trace_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")

        log_event({"event": "start", "runner": "litellm", "model": cfg.model, "sandbox": str(sandbox_dir)})

        try:
            for turn in range(1, cfg.max_turns + 1):
                if time.time() >= deadline:
                    log_event({"event": "timeout", "turn": turn})
                    return RunnerResult(
                        ok=False,
                        turns=turn - 1,
                        wall_sec=time.time() - t0,
                        final_message=final_msg,
                        error="Wall-clock budget exhausted",
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        cost_usd=cost_usd,
                    )

                _compact_messages(messages)
                resp = litellm.completion(model=cfg.model, messages=messages, tools=TOOLS_SPEC)
                usage = getattr(resp, "usage", None)
                if usage:
                    tokens_in += int(getattr(usage, "prompt_tokens", 0) or 0)
                    tokens_out += int(getattr(usage, "completion_tokens", 0) or 0)
                try:
                    cost_usd += float(litellm.completion_cost(completion_response=resp) or 0.0)
                except Exception:
                    pass

                msg = resp.choices[0].message
                content = msg.content or ""
                tool_calls = getattr(msg, "tool_calls", None) or []

                assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
                if tool_calls:
                    assistant_entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in tool_calls
                    ]
                messages.append(assistant_entry)

                if not tool_calls:
                    final_msg = content
                    log_event({"event": "finish", "turn": turn, "content": content})
                    return RunnerResult(
                        ok=True,
                        turns=turn,
                        wall_sec=time.time() - t0,
                        final_message=final_msg,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        cost_usd=cost_usd,
                    )

                for tc in tool_calls:
                    name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except Exception:
                        args = {}
                    out_str, rc = self._exec_tool(
                        name, args, sandbox_dir, scratch, cfg.readonly_paths, env, deadline, active_pgids
                    )
                    log_event(
                        {
                            "event": "tool_call",
                            "turn": turn,
                            "tool": name,
                            "args": args,
                            "returncode": rc,
                            "reasoning": content[:800],
                            "output": _truncate(out_str, 8000),
                        }
                    )
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": _truncate(out_str, 16000)})

            log_event({"event": "max_turns_reached", "turns": cfg.max_turns})
            return RunnerResult(
                ok=False,
                turns=cfg.max_turns,
                wall_sec=time.time() - t0,
                final_message=final_msg,
                error=f"Reached max_turns={cfg.max_turns}",
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
            )
        finally:
            # Clean up any backgrounded jobs spawned during this agent session on exit
            for pgid in list(active_pgids):
                _kill_pgid(pgid)
            active_pgids.clear()

    @staticmethod
    def _exec_tool(
        name: str,
        args: dict[str, Any],
        sandbox_dir: Path,
        scratch_dir: Path | None,
        readonly_paths: tuple[str, ...],
        env: dict[str, str],
        deadline: float,
        active_pgids: set[int] | None = None,
    ) -> tuple[str, int]:
        try:
            if name == "bash":
                cmd = str(args.get("command", ""))
                rem = max(5, int(deadline - time.time()))
                timeout = min(int(args.get("timeout_sec", 1800)), rem)
                proc = subprocess.Popen(
                    cmd,
                    shell=True,
                    cwd=str(sandbox_dir),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    errors="replace",
                    start_new_session=(os.name != "nt"),
                )
                if active_pgids is not None and os.name != "nt":
                    active_pgids.add(proc.pid)
                try:
                    out, err = proc.communicate(timeout=timeout)
                    combined = (out or "") + (("\n[stderr]\n" + err) if err else "")
                    return combined, proc.returncode
                except subprocess.TimeoutExpired:
                    _kill_process_tree(proc)
                    if active_pgids is not None:
                        active_pgids.discard(proc.pid)
                    try:
                        out, err = proc.communicate(timeout=5)
                    except Exception:
                        out, err = "", ""
                    combined = (out or "") + (("\n[stderr]\n" + err) if err else "")
                    return f"{combined}\n[TIMEOUT after {timeout}s — process group terminated]", 124
            if name == "read_file":
                target = resolve_sandbox_path(sandbox_dir, str(args["path"]), scratch_dir)
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                s = max(1, int(args.get("start_line", 1))) - 1
                e = min(len(lines), int(args.get("end_line", s + 400)))
                numbered = [f"{i + 1}: {lines[i]}" for i in range(s, e)]
                return "\n".join(numbered), 0
            if name == "write_file":
                target = resolve_sandbox_path(sandbox_dir, str(args["path"]), scratch_dir)
                check_not_readonly(target, sandbox_dir, readonly_paths)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(str(args.get("content", "")), encoding="utf-8")
                return f"Wrote {len(str(args.get('content', '')))} bytes to {target}", 0
            if name == "edit_file":
                target = resolve_sandbox_path(sandbox_dir, str(args["path"]), scratch_dir)
                check_not_readonly(target, sandbox_dir, readonly_paths)
                text = target.read_text(encoding="utf-8")
                old = str(args["target"])
                new = str(args["replacement"])
                if old not in text:
                    return "ERROR: target text not found in file", 1
                target.write_text(text.replace(old, new, 1), encoding="utf-8")
                return f"Edited {target}", 0
            if name == "list_files":
                target = resolve_sandbox_path(sandbox_dir, str(args.get("path", ".")), scratch_dir)
                files = sorted(str(p.relative_to(sandbox_dir)) for p in target.rglob("*") if p.is_file())
                return "\n".join(files[:500]), 0
            return f"Unknown tool: {name}", 1
        except Exception as exc:
            return f"Tool error ({type(exc).__name__}): {exc}", 1
