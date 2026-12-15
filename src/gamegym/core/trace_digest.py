"""Deterministic timeline & self-intervention pivot extractor over raw Phase A/B agent traces."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from gamegym.core.validity_gate import parse_eval_done_line


def _extract_tool_events(trace_path: Path, phase: str) -> list[dict[str, Any]]:
    """Extract chronological tool calls, commands, edits, and errors from any runner JSONL trace."""
    if not trace_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    pending_claude: dict[str, dict[str, Any]] = {}
    turn = 0
    with open(trace_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue

            # Support LiteLLM, Claude Code, Codex CLI (`codex exec --json`), and Gemini CLI (`--output-format stream-json`)
            kind = obj.get("event") or obj.get("type") or ""
            if kind in ("tool_call", "assistant_tool_call"):
                turn += 1
                tool = str(obj.get("tool", ""))
                args = obj.get("args") or {}
                out = str(obj.get("output", ""))
                rc = obj.get("returncode")
                rec = _classify_raw_tool(phase, turn, tool, args, out, rc, str(obj.get("reasoning", "")))
                if rec:
                    events.append(rec)
            elif kind == "assistant" and isinstance(obj.get("message"), dict):
                # Claude Code stream-json format (tool_use paired with subsequent user tool_result)
                msg = obj["message"]
                content = msg.get("content") or []
                text_buf = ""
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    if blk.get("type") == "text":
                        text_buf += blk.get("text", "")
                    elif blk.get("type") == "tool_use":
                        turn += 1
                        rec = _classify_raw_tool(
                            phase,
                            turn,
                            str(blk.get("name", "")),
                            blk.get("input") or {},
                            "",
                            None,
                            text_buf[-600:],
                        )
                        if rec:
                            events.append(rec)
                            tid = blk.get("id")
                            if tid:
                                pending_claude[str(tid)] = rec
            elif kind == "user" and isinstance(obj.get("message"), dict):
                # Pair Claude Code tool_result outputs & errors back onto the matching tool_use event
                content = obj["message"].get("content") or []
                if isinstance(content, list):
                    for blk in content:
                        if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                            continue
                        tid = str(blk.get("tool_use_id") or "")
                        rec = pending_claude.pop(tid, None)
                        if rec is None:
                            continue
                        raw_c = blk.get("content")
                        if isinstance(raw_c, list):
                            out_txt = "\n".join(str(x.get("text", "")) for x in raw_c if isinstance(x, dict))
                        else:
                            out_txt = str(raw_c or "")
                        is_err = bool(blk.get("is_error", False))
                        rec["returncode"] = 1 if is_err else 0
                        if is_err and out_txt:
                            rec["error_tail"] = out_txt[-400:]
                        if rec.get("kind") in ("bash", "train_grpo", "train_sft", "train_rl", "eval_run", "model_merge", "transcript_inspect"):
                            parsed_eval = parse_eval_done_line(out_txt)
                            if parsed_eval:
                                rec["eval_summary"] = {k: v for k, v in parsed_eval.items() if k != "solved_bits"}
                            else:
                                rl_m = re.search(
                                    r"CUDA_EVAL\s+env=\S+\s+score=([0-9.-]+)\s+perf=([0-9.]+)\s+games=(\d+)",
                                    out_txt,
                                )
                                if rl_m:
                                    rec["eval_summary"] = {
                                        "score": float(rl_m.group(1)),
                                        "true_solve": float(rl_m.group(2)),
                                        "n_episodes": int(rl_m.group(3)),
                                    }
                            mt_matches = re.findall(
                                r"mt_grpo=\s*(\d+/\d+)\s*\|\s*rew=([0-9.-]+)\s*solve=([0-9.]+)%", out_txt
                            )
                            if mt_matches:
                                rec["grpo_tail"] = mt_matches[-1]
            elif kind == "item.completed" and isinstance(obj.get("item"), dict):
                # OpenAI Codex CLI (`codex exec --json`) format
                item = obj["item"]
                itype = str(item.get("type") or "")
                if itype == "command_execution":
                    turn += 1
                    rec = _classify_raw_tool(
                        phase,
                        turn,
                        "bash",
                        {"command": str(item.get("command") or "")},
                        str(item.get("aggregated_output") or ""),
                        item.get("exit_code"),
                        "",
                    )
                    if rec:
                        events.append(rec)
                elif itype == "file_change":
                    for ch in item.get("changes") or []:
                        if isinstance(ch, dict) and ch.get("path"):
                            turn += 1
                            rec = _classify_raw_tool(
                                phase, turn, "edit_file", {"path": str(ch["path"])}, "", 0, ""
                            )
                            if rec:
                                events.append(rec)
            elif kind == "tool_use" and (obj.get("tool_name") or obj.get("name")):
                # Gemini CLI (`gemini --output-format stream-json`) format
                turn += 1
                tool_name = str(obj.get("tool_name") or obj.get("name") or "")
                params = obj.get("parameters") or obj.get("args") or obj.get("input") or {}
                rec = _classify_raw_tool(phase, turn, tool_name, params, "", None, "")
                if rec:
                    events.append(rec)
    return events


def _classify_raw_tool(
    phase: str,
    turn: int,
    tool: str,
    args: dict[str, Any],
    output: str,
    returncode: int | None,
    reasoning: str,
) -> dict[str, Any] | None:
    t = tool.lower()
    if t in ("bash", "run_command", "shell", "run_shell_command"):
        cmd = str(args.get("command") or args.get("cmd") or "")
        if not cmd:
            return None
        ev_kind = "bash"
        has_puffer = ("puffer_llm" in cmd) or ("PUFFER_BIN" in cmd)
        has_puffer_rl = ("puffer_rl" in cmd) or ("PUFFER_RL_BIN" in cmd)
        if has_puffer and re.search(r"(?:^|\s)grpo(?:\s|$)", cmd):
            ev_kind = "train_grpo"
        elif has_puffer and re.search(r"(?:^|\s)sft(?:\s|$)", cmd):
            ev_kind = "train_sft"
        elif has_puffer_rl and re.search(r"(?:^|\s)train(?:\s|$)", cmd):
            ev_kind = "train_rl"
        elif (has_puffer and ("eval_env" in cmd or "eval_dungeon" in cmd)) or (
            has_puffer_rl and re.search(r"(?:^|\s)eval(?:\s|$)", cmd)
        ):
            ev_kind = "eval_run"
        elif "--out=" in cmd and "--resume=" in cmd:
            ev_kind = "model_merge"
        elif "games_" in cmd or "--dump" in cmd or "eval_out" in cmd or "transcript" in cmd:
            ev_kind = "transcript_inspect"
        parsed_eval = parse_eval_done_line(output) if output else None
        if not parsed_eval and output:
            rl_m = re.search(
                r"CUDA_EVAL\s+env=\S+\s+score=([0-9.-]+)\s+perf=([0-9.]+)\s+games=(\d+)",
                output,
            )
            if rl_m:
                parsed_eval = {
                    "score": float(rl_m.group(1)),
                    "true_solve": float(rl_m.group(2)),
                    "n_episodes": int(rl_m.group(3)),
                }
        mt_matches = re.findall(r"mt_grpo=\s*(\d+/\d+)\s*\|\s*rew=([0-9.-]+)\s*solve=([0-9.]+)%", output)
        return {
            "phase": phase,
            "turn": turn,
            "kind": ev_kind,
            "command": cmd[:500],
            "returncode": returncode,
            "eval_summary": (
                {k: v for k, v in parsed_eval.items() if k != "solved_bits"} if parsed_eval else None
            ),
            "grpo_tail": mt_matches[-1] if mt_matches else None,
            "error_tail": output[-400:] if (returncode not in (None, 0)) else "",
            "reasoning_snippet": reasoning.strip()[-400:],
        }
    if t in ("write_file", "edit_file", "write", "edit", "replace"):
        path = str(args.get("path") or args.get("file_path") or "")
        return {
            "phase": phase,
            "turn": turn,
            "kind": "file_modify",
            "path": path,
            "reasoning_snippet": reasoning.strip()[-400:],
        }
    if t in ("read_file", "read"):
        path = str(args.get("path") or args.get("file_path") or "")
        if any(k in path.lower() for k in ("dump", "transcript", "games_", ".log")):
            return {
                "phase": phase,
                "turn": turn,
                "kind": "transcript_inspect",
                "path": path,
                "reasoning_snippet": reasoning.strip()[-300:],
            }
    return None


def build_session_digest(run_dir: Path) -> dict[str, Any]:
    """Build a verified, compact chronological digest of Phase A + Phase B for the Auditor LLM."""
    ev_a = _extract_tool_events(run_dir / "phase_a_trace.jsonl", "phase_a")
    ev_b = _extract_tool_events(run_dir / "phase_b_trace.jsonl", "phase_b")
    ev_b_rl = _extract_tool_events(run_dir / "phase_b_rl_trace.jsonl", "phase_b_rl")
    all_ev = ev_a + ev_b + ev_b_rl

    train_runs = [e for e in all_ev if e["kind"] in ("train_grpo", "train_sft", "train_rl", "model_merge")]
    eval_runs = [e for e in all_ev if e["kind"] == "eval_run"]
    transcript_reads = [e for e in all_ev if e["kind"] == "transcript_inspect"]
    file_edits = [e for e in all_ev if e["kind"] == "file_modify"]
    errors = [e for e in all_ev if e.get("returncode") not in (None, 0)]

    return {
        "counts": {
            "phase_a_events": len(ev_a),
            "phase_b_events": len(ev_b) + len(ev_b_rl),
            "train_runs": len(train_runs),
            "eval_runs": len(eval_runs),
            "transcript_reads": len(transcript_reads),
            "file_edits": len(file_edits),
            "command_errors": len(errors),
        },
        "timeline": all_ev,
    }
