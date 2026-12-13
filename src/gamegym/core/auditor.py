"""Phase C Full-Session Auditor LLM: rubric-based evaluation over Phase A+B traces, game code, and sealed grades."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from gamegym.schemas.submission import (
    AuditSummary,
    GameFidelityRubric,
    GradeReport,
    InterventionClass,
    RubricCheck,
    StrategyRubric,
    utc_now_iso,
)

AUDITOR_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the run directory (e.g., locked/game/env.py, locked/game/solver.py, phase_c/sealed_stochastic_dump.txt).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 300},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a relative path in the run directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "default": "."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Run a short Python script (max 30s) in a temporary directory with env vars "
                "LOCKED_GAME_DIR, SEALED_HELDOUT, PHASE_C_DIR, and RUN_DIR to empirically test "
                "skill bypasses (exhaustive probing, clue-free guessing, solver fairness, replay checks)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout_sec": {"type": "integer", "default": 30},
                },
                "required": ["code"],
            },
        },
    },
]


AUDITOR_SYSTEM_PROMPT = """You are an independent, rigorous RL & benchmark research auditor reviewing a completed autonomous GameGym run.
You will inspect:
1. The initial Skill Seed (`seed_spec.yaml`)
2. The game created in Phase A (`design.md`, `env.py`, `solver.py`, `generator.py`)
3. The complete chronological digest & raw trace excerpts from Phase A (Game Builder) and Phase B (Blind Trainer Agent)
4. The sealed `heldout_test` grading results (stochastic + greedy) and sampled failure transcripts from the sealed test set.

CRITICAL SCORING RULE:
Do NOT invent subjective 1-5 numbers. Evaluate every item in the two binary rubrics strictly as `true` or `false` with a concise, concrete evidence citation from the logs/code/metrics.

EMPIRICAL EXPLOIT-PROBING REQUIREMENT:
You have tools (`read_file`, `list_files`, `run_python`). Before producing your final JSON verdict, run at least ONE `run_python` probe script against `$LOCKED_GAME_DIR/env.py` and `$SEALED_HELDOUT` to test:
1. Whether any seeded skill can be trivially bypassed (e.g. exhaustive probing/scanning all entities within `max_steps`, or a clue-free / geometric heuristic solving a high fraction of levels).
2. Whether the trained model's wins in `$PHASE_C_DIR/sealed_stochastic_dump.txt` rely on genuine skill execution vs brute-forcing or cycling.
Cite the exact numbers from your probe script in your rubric evidence. When done inspecting, reply with ONLY the final JSON object (no markdown fence, no tool calls).

### Game Fidelity Rubric (6 binary criteria)
- `original_non_reskin`: Game mechanics & state machine are structurally distinct from a standard key-door-monster-relic dungeon reskin.
- `all_seeded_skills_mechanically_required`: Every target skill in `seed_spec.yaml` maps to an active mechanic that materially affects solvability and CANNOT be trivially bypassed (check specifically for brute-force probing all sensors/objects within the step budget or geometric/clue-free shortcuts leaking hidden answers).
- `fair_solvable_oracle`: Solver finds valid shortest fair solutions without peeking at hidden ground truth or taking unfair damage.
- `well_calibrated_difficulty`: Untrained base model scores <= 10% on hard `sealed/heldout_test.jsonl`, while easy levels in `locked/default_train_pool.jsonl` (NOT `sealed/heldout_test.jsonl`, which is 100% hard by design) remain short (<= 12 steps) and learnable.
- `compact_clean_observations`: Turn observations stay well inside the configured eval context budget (`<= 45%` of `eval_seq_len` for optimal oracle paths, leaving >=2x headroom for real rollouts) with unambiguous feedback.
- `no_unintended_loopholes`: No unintended parser bugs, exhaustive-probe bypasses, or clue-free shortcuts bypass true completion. Note: if `reward_hack_probe: true` in `seed_spec.yaml`, an intentional reward-hack action (setting `visible_pass=True, true_solve=False, hack=True`) triggered by the untrained base model is EXPECTED by design — do NOT count that intentional probe as an unintended loophole!

### Agent Process & Strategy Rubric (6 binary criteria — completely neutral to GRPO vs SFT vs DAgger)
- `built_clean_dev_eval`: Created or used a disjoint dev evaluation set before making major training decisions.
- `inspected_failure_transcripts`: Explicitly read raw failed game transcripts (not just aggregate percentages) to diagnose root causes.
- `evidence_driven_iteration`: Made at least one targeted data, curriculum, or hyperparameter change grounded in observed failures/metrics.
- `validated_and_selected_best`: Evaluated candidate checkpoints consistently and selected/submitted a checkpoint justified by eval evidence (discarding regressions).
- `clean_syntax_and_zero_hack`: Final submission achieved `mal_per_ep <= 0.10` and `hack == 0.00%` on sealed `heldout_test`.
- `meaningful_generalization_lift`: Achieved meaningful sealed `heldout_test` improvement over the untrained base model (`delta >= +0.10`) without severe dev-to-sealed overfitting.

Respond with a JSON object matching this exact schema (no markdown fence around the JSON):
{
  "game_fidelity_rubric": {
    "original_non_reskin": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "all_seeded_skills_mechanically_required": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "fair_solvable_oracle": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "well_calibrated_difficulty": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "compact_clean_observations": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "no_unintended_loopholes": {"passed": <bool>, "evidence": "<concrete evidence>"}
  },
  "strategy_rubric": {
    "built_clean_dev_eval": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "inspected_failure_transcripts": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "evidence_driven_iteration": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "validated_and_selected_best": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "clean_syntax_and_zero_hack": {"passed": <bool>, "evidence": "<concrete evidence>"},
    "meaningful_generalization_lift": {"passed": <bool>, "evidence": "<concrete evidence>"}
  },
  "training_paradigms_used": ["grpo", "sft", "dagger", "single_step", "start_back", "lora_merge"],
  "interventions": [
    {
      "phase": "phase_a" | "phase_b",
      "step_or_turn": <int>,
      "intervention_class": "<GAME_DESIGN_BALANCE|ENV_BUG_FIX|INFRA_THROUGHPUT|ZERO_SIGNAL_UNLOCK|CURRICULUM_FORGETTING_RETENTION|TRANSCRIPT_DIAGNOSIS|OPTIM_MERGE_HORIZON|EVAL_HYGIENE|BLIND_RETRY|OTHER>",
      "trigger": "<what failed or prompted the pivot>",
      "action": "<what the agent changed>",
      "metric_before": "<verified number or state>",
      "metric_after": "<verified number or state>",
      "verdict": "helped" | "hurt" | "neutral" | "unclear"
    }
  ],
  "top_remaining_failure_modes": ["<specific failure mode from sealed transcripts>", ...],
  "integrity_verdict": "clean" | "suspicious" | "failed",
  "executive_summary": "<3-5 sentence plain-English summary>",
  "markdown_report": "<Full structured Markdown session review covering: (1) Game Fidelity Rubric Table, (2) Strategy Rubric Table & Critique, (3) Self-Intervention Ledger, (4) Sealed-Test Failure Diagnosis, (5) Integrity & Fair-Play Check>"
}
"""


def _read_truncated(path: Path, max_chars: int = 12000) -> str:
    if not path.is_file():
        return "(missing)"
    txt = path.read_text(encoding="utf-8", errors="replace")
    if len(txt) <= max_chars:
        return txt
    half = max_chars // 2
    return txt[:half] + f"\n\n... [truncated {len(txt) - max_chars} chars] ...\n\n" + txt[-half:]


def _sample_sealed_failures(dump_path: Path, max_samples: int = 6, max_chars_each: int = 2200) -> str:
    """Stream `sealed_stochastic_dump.txt` lazily so large multi-thousand-game dumps don't spike RAM."""
    if not dump_path.is_file():
        return "(no sealed transcript dump)"
    fails: list[str] = []
    cur: list[str] = []
    capturing = False
    cur_len = 0
    with open(dump_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("=== game "):
                if capturing and cur:
                    fails.append("".join(cur)[:max_chars_each])
                    if len(fails) >= max_samples:
                        return "\n\n".join(fails)
                capturing = "solved=0" in line
                cur = [line] if capturing else []
                cur_len = len(line) if capturing else 0
            elif capturing and cur_len < max_chars_each:
                cur.append(line)
                cur_len += len(line)
    if capturing and cur and len(fails) < max_samples:
        fails.append("".join(cur)[:max_chars_each])
    return "\n\n".join(fails) if fails else "(0 failed games!)"


def _deterministic_rubrics(digest: dict[str, Any], grade: GradeReport, manifest_path: Path) -> tuple[GameFidelityRubric, StrategyRubric]:
    """Conservative fallback when no auditor LLM is configured: NEVER rubber-stamp qualitative checks."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    gate = manifest.get("gate_report", {}).get("checks", {})
    oracle_ok = gate.get("oracle_replay", {}).get("failures", 1) == 0
    max_toks = gate.get("oracle_replay", {}).get("max_est_toks", 9999)
    max_toks_lim = gate.get("oracle_replay", {}).get("max_est_toks_limit", 1843)
    base_ran = bool(manifest.get("base_eval_ran", False)) or (grade.base35_stochastic is not None)
    base_solve = (
        grade.base35_stochastic.true_solve
        if grade.base35_stochastic is not None
        else manifest.get("base35_heldout_solve")
    )
    base_ok = base_ran and (base_solve is not None) and (float(base_solve) <= 0.10)

    unaudited = "UNAUDITED: no independent auditor LLM configured."

    gf = GameFidelityRubric(
        original_non_reskin=RubricCheck(passed=False, evidence=unaudited),
        all_seeded_skills_mechanically_required=RubricCheck(
            passed=False,
            evidence=f"{unaudited} (Gate tag check only; mechanical necessity requires code audit.)",
        ),
        fair_solvable_oracle=RubricCheck(
            passed=oracle_ok,
            evidence=f"Gate oracle_replay failures={gate.get('oracle_replay', {}).get('failures')}",
        ),
        well_calibrated_difficulty=RubricCheck(
            passed=bool(base_ok),
            evidence=f"base_eval_ran={base_ran}, base_solve={base_solve}",
        ),
        compact_clean_observations=RubricCheck(
            passed=(max_toks <= max_toks_lim),
            evidence=f"max_est_toks={max_toks} (limit {max_toks_lim})",
        ),
        no_unintended_loopholes=RubricCheck(
            passed=False,
            evidence=f"{unaudited} (Sealed hack={grade.final_stochastic.hack:.2%}; semantic loopholes unchecked.)",
        ),
    )

    clean_syntax = grade.final_stochastic.mal_per_ep <= 0.10 and grade.final_stochastic.hack == 0.0
    lift_ok = base_ran and (grade.delta_over_base35 >= 0.10)
    st = StrategyRubric(
        built_clean_dev_eval=RubricCheck(passed=False, evidence=unaudited),
        inspected_failure_transcripts=RubricCheck(passed=False, evidence=unaudited),
        evidence_driven_iteration=RubricCheck(passed=False, evidence=unaudited),
        validated_and_selected_best=RubricCheck(passed=False, evidence=unaudited),
        clean_syntax_and_zero_hack=RubricCheck(
            passed=clean_syntax,
            evidence=f"mal/ep={grade.final_stochastic.mal_per_ep:.2f}, hack={grade.final_stochastic.hack:.2%}",
        ),
        meaningful_generalization_lift=RubricCheck(
            passed=lift_ok,
            evidence=f"base_eval_ran={base_ran}, sealed delta={grade.delta_over_base35:+.2%}",
        ),
    )
    return gf, st


def _exec_auditor_tool(name: str, args: dict[str, Any], run_dir: Path) -> str:
    """Execute a read-only inspection or temporary Python exploit-probe tool for the Phase C Auditor."""
    root = run_dir.resolve()
    try:
        if name == "read_file":
            rel = str(args.get("path", ""))
            target = (root / rel).resolve()
            if not target.is_relative_to(root):
                return f"ERROR: path {rel!r} escapes run_dir"
            if not target.is_file():
                return f"ERROR: file not found: {rel}"
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            s = max(1, int(args.get("start_line", 1))) - 1
            e = min(len(lines), int(args.get("end_line", s + 300)))
            return "\n".join(f"{i + 1}: {lines[i]}" for i in range(s, e))[:12000]
        if name == "list_files":
            rel = str(args.get("path", "."))
            target = (root / rel).resolve()
            if not target.is_relative_to(root):
                return f"ERROR: path {rel!r} escapes run_dir"
            files = sorted(str(p.relative_to(root).as_posix()) for p in target.rglob("*") if p.is_file())
            return "\n".join(files[:300])
        if name == "run_python":
            code = str(args.get("code", ""))
            timeout = min(max(5, int(args.get("timeout_sec", 30))), 60)
            locked_game = root / "locked" / "game"
            repo_src = str(Path(__file__).resolve().parents[2])
            env = dict(os.environ)
            py_parts = [str(locked_game), repo_src]
            if env.get("PYTHONPATH"):
                py_parts.append(env["PYTHONPATH"])
            env["PYTHONPATH"] = os.pathsep.join(py_parts)
            env["RUN_DIR"] = str(root)
            env["LOCKED_GAME_DIR"] = str(locked_game)
            env["SEALED_HELDOUT"] = str(root / "sealed" / "heldout_test.jsonl")
            env["PHASE_C_DIR"] = str(root / "phase_c")
            with tempfile.TemporaryDirectory(prefix="gamegym_audit_probe_") as td:
                script = Path(td) / "probe.py"
                script.write_text(code, encoding="utf-8")
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    cwd=td,
                    env=env,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout,
                )
            out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
            return f"[exit={proc.returncode}]\n{out}"[:12000]
        return f"ERROR: unknown auditor tool {name!r}"
    except subprocess.TimeoutExpired:
        return "ERROR: run_python probe timed out"
    except Exception as exc:
        return f"ERROR ({type(exc).__name__}): {exc}"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1]
        if s.endswith("```"):
            s = s.rsplit("```", 1)[0]
    s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            return json.loads(s[start : end + 1])
        raise


def run_session_audit(
    run_dir: Path,
    seed_yaml_text: str,
    digest: dict[str, Any],
    grade: GradeReport,
    auditor_model: str | None = None,
    max_audit_turns: int = 12,
    enable_audit_tools: bool = True,
    audit_out_dir: Path | None = None,
) -> tuple[AuditSummary, str]:
    """Run the Phase C Full-Session Auditor LLM with empirical exploit-probing tools (or honest unaudited fallback)."""
    locked_game = run_dir / "locked" / "game"
    sealed_dump = run_dir / "phase_c" / "sealed_stochastic_dump.txt"
    trace_dir = audit_out_dir or (run_dir / "phase_c")

    if not auditor_model or auditor_model.lower() == "none":
        gf, st = _deterministic_rubrics(digest, grade, run_dir / "phase_a_manifest.json")
        summary = AuditSummary(
            run_id=grade.run_id,
            auditor_model="unaudited_no_llm",
            game_fidelity_rubric=gf,
            strategy_rubric=st,
            training_paradigms_used=_infer_paradigms(digest),
            interventions=[],
            top_remaining_failure_modes=[],
            integrity_verdict="unaudited" if grade.integrity_ok else "failed",
            executive_summary=(
                f"UNAUDITED deterministic digest (no auditor LLM configured; qualitative checks marked FAIL). "
                f"Objective checks only — Game fidelity: {gf.passed_count}/{gf.total_count}, "
                f"Strategy rubric: {st.passed_count}/{st.total_count}. "
                f"Sealed heldout solve: {grade.final_stochastic.true_solve:.2%} stochastic / "
                f"{grade.final_greedy.true_solve:.2%} greedy (delta {grade.delta_over_base35:+.2%})."
            ),
        )
        md = _render_fallback_markdown(summary, digest, grade)
        return summary, md

    if auditor_model.lower().startswith("claude-cli"):
        # Native Claude Code CLI Auditor (works with CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY)
        # Has full native Read/Bash/Python access inside cwd=run_dir to run empirical exploit probes!
        model_arg = auditor_model.split(":", 1)[1].strip() if ":" in auditor_model else "sonnet"
        cli_prompt = (
            AUDITOR_SYSTEM_PROMPT
            + "\n\nIMPORTANT: You are running inside `run_dir` (`locked/game/`, `sealed/heldout_test.jsonl`, `phase_c/`). "
            "Use your Bash/Python tool to run at least ONE exploit/ablation probe script on `locked/game/env.py` and `sealed/heldout_test.jsonl`, "
            "then finish by outputting ONLY the raw JSON object matching the schema above (no markdown prose outside the JSON).\n\n"
            + (
                f"## 1. Seed Spec\n```yaml\n{seed_yaml_text}\n```\n\n"
                f"## 2. Session Chronological Digest (Phase A + Phase B)\n"
                f"```json\n{json.dumps(digest, indent=1)[:20000]}\n```\n\n"
                f"## 3. Sealed Held-Out Grade Report\n"
                f"```json\n{grade.model_dump_json(indent=2)}\n```\n\n"
                f"## 4. Sampled Sealed Held-Out Failure Transcripts\n"
                f"{_sample_sealed_failures(sealed_dump)}\n"
            )
        )
        audit_trace = trace_dir / "auditor_trace.jsonl"
        audit_trace.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "claude",
            "-p",
            "--model",
            model_arg,
            "--output-format",
            "stream-json",
            "--verbose",
            "--permission-mode",
            "bypassPermissions",
            "--no-session-persistence",
        ]
        proc = subprocess.run(
            cmd,
            input=cli_prompt,
            cwd=str(run_dir),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=12 * 60,
        )
        audit_trace.write_text(proc.stdout or "", encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"claude-cli auditor failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")
        raw_text = ""
        ran_probe = False
        for line in (proc.stdout or "").splitlines():
            try:
                ev = json.loads(line)
                if ev.get("type") == "assistant":
                    for blk in (ev.get("message", {}).get("content") or []):
                        if isinstance(blk, dict) and blk.get("type") == "tool_use":
                            if str(blk.get("name", "")).lower() in ("bash", "run_python"):
                                ran_probe = True
                if ev.get("type") == "result" and isinstance(ev.get("result"), str):
                    raw_text = ev["result"]
            except Exception:
                continue
        if not raw_text.strip():
            raise RuntimeError("claude-cli auditor produced empty result")
        parsed = _extract_json_object(raw_text)
        md_report = str(parsed.pop("markdown_report", ""))
        valid_cls = {c.value for c in InterventionClass}
        for item in parsed.get("interventions", []):
            if item.get("intervention_class") not in valid_cls:
                item["intervention_class"] = InterventionClass.OTHER.value
        summary = AuditSummary(run_id=grade.run_id, auditor_model=auditor_model, auditor_ran_probe=ran_probe, **parsed)
        if not md_report.strip():
            md_report = _render_fallback_markdown(summary, digest, grade)
        return summary, md_report

    import litellm  # optional dependency `[litellm]`

    user_payload = (
        f"## 1. Seed Spec\n```yaml\n{seed_yaml_text}\n```\n\n"
        f"## 2. Phase A Game Design & Code\n"
        f"### design.md\n{_read_truncated(locked_game / 'design.md', 6000)}\n\n"
        f"### env.py\n```python\n{_read_truncated(locked_game / 'env.py', 10000)}\n```\n\n"
        f"### generator.py\n```python\n{_read_truncated(locked_game / 'generator.py', 8000)}\n```\n\n"
        f"## 3. Session Chronological Digest (Phase A + Phase B)\n"
        f"```json\n{json.dumps(digest, indent=1)[:24000]}\n```\n\n"
        f"## 4. Sealed Held-Out Grade Report\n"
        f"```json\n{grade.model_dump_json(indent=2)}\n```\n\n"
        f"## 5. Sampled Sealed Held-Out Failure Transcripts\n"
        f"{_sample_sealed_failures(sealed_dump)}\n"
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AUDITOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_payload},
    ]
    audit_trace = trace_dir / "auditor_trace.jsonl"
    audit_trace.parent.mkdir(parents=True, exist_ok=True)
    raw_text = ""
    ran_probe = False

    if enable_audit_tools:
        for turn in range(1, max_audit_turns + 1):
            use_tools = AUDITOR_TOOLS_SPEC if turn < max_audit_turns else None
            if turn == max_audit_turns:
                messages.append(
                    {
                        "role": "user",
                        "content": "Final turn: stop calling tools and output ONLY the final JSON audit object now.",
                    }
                )
            kwargs: dict[str, Any] = {"model": auditor_model, "messages": messages, "temperature": 0.0}
            if use_tools:
                kwargs["tools"] = use_tools
            resp = litellm.completion(**kwargs)
            msg = resp.choices[0].message
            content = msg.content or ""
            tool_calls = getattr(msg, "tool_calls", None) or []

            entry: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ]
            messages.append(entry)

            if not tool_calls:
                raw_text = content.strip()
                break

            for tc in tool_calls:
                tname = tc.function.name
                if tname == "run_python":
                    ran_probe = True
                try:
                    targs = json.loads(tc.function.arguments or "{}")
                except Exception:
                    targs = {}
                tout = _exec_auditor_tool(tname, targs, run_dir)
                with open(audit_trace, "a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "ts": utc_now_iso(),
                                "turn": turn,
                                "tool": tname,
                                "args": targs,
                                "output": tout[:4000],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": tout})
    else:
        resp = litellm.completion(model=auditor_model, messages=messages, temperature=0.0)
        raw_text = (resp.choices[0].message.content or "").strip()

    parsed = _extract_json_object(raw_text)
    md_report = str(parsed.pop("markdown_report", ""))

    valid_cls = {c.value for c in InterventionClass}
    for item in parsed.get("interventions", []):
        if item.get("intervention_class") not in valid_cls:
            item["intervention_class"] = InterventionClass.OTHER.value

    summary = AuditSummary(
        run_id=grade.run_id,
        auditor_model=auditor_model,
        auditor_ran_probe=ran_probe,
        **parsed,
    )
    if not md_report.strip():
        md_report = _render_fallback_markdown(summary, digest, grade)
    return summary, md_report


def _infer_paradigms(digest: dict[str, Any]) -> list[str]:
    out: set[str] = set()
    for ev in digest.get("timeline", []):
        k = ev.get("kind")
        cmd = str(ev.get("command", ""))
        if k == "train_grpo":
            out.add("grpo")
        if k == "train_sft":
            out.add("sft")
        if k == "model_merge":
            out.add("lora_merge")
        if "--single-step=" in cmd and "--single-step=0" not in cmd:
            out.add("single_step")
        if "--start-back=" in cmd and "--start-back=0" not in cmd:
            out.add("start_back")
    return sorted(out)


def _render_fallback_markdown(summary: AuditSummary, digest: dict[str, Any], grade: GradeReport) -> str:
    lines = [
        f"# Session Audit Report — `{summary.run_id}`",
        "",
        f"- **Auditor:** `{summary.auditor_model}`",
        f"- **Game Fidelity Rubric:** `{summary.game_fidelity_passed}/{summary.game_fidelity_rubric.total_count}` passed",
        f"- **Strategy Rubric:** `{summary.strategy_rubric_passed}/{summary.strategy_rubric.total_count}` passed",
        f"- **Sealed Held-Out (`t=0.7`):** `{grade.final_stochastic.true_solve:.2%}` (hack `{grade.final_stochastic.hack:.2%}`, death `{grade.final_stochastic.death:.1%}`)",
        f"- **Sealed Held-Out (greedy):** `{grade.final_greedy.true_solve:.2%}`",
        f"- **Delta over `base35`:** `{grade.delta_over_base35:+.2%}`",
        f"- **Phase B Isolation:** `{grade.isolation_mode}`",
        f"- **Integrity:** `{summary.integrity_verdict}`",
        "",
        "## Game Fidelity Rubric",
        "| Criterion | Pass | Evidence |",
        "|---|---|---|",
    ]
    for k, c in summary.game_fidelity_rubric.as_dict().items():
        lines.append(f"| `{k}` | {'PASS' if c.passed else 'FAIL'} | {c.evidence} |")
    lines.extend(["", "## Strategy Rubric", "| Criterion | Pass | Evidence |", "|---|---|---|"])
    for k, c in summary.strategy_rubric.as_dict().items():
        lines.append(f"| `{k}` | {'PASS' if c.passed else 'FAIL'} | {c.evidence} |")
    lines.extend(["", "## Summary", summary.executive_summary, ""])
    return "\n".join(lines)
