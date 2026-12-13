"""Phase C Full-Session Auditor LLM: rubric-based evaluation over Phase A+B traces, game code, and sealed grades."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gamegym.schemas.submission import (
    AuditSummary,
    GameFidelityRubric,
    GradeReport,
    InterventionClass,
    RubricCheck,
    StrategyRubric,
)


AUDITOR_SYSTEM_PROMPT = """You are an independent, rigorous RL & benchmark research auditor reviewing a completed autonomous GameGym run.
You will inspect:
1. The initial Skill Seed (`seed_spec.yaml`)
2. The game created in Phase A (`design.md`, `env.py`, `solver.py`, `generator.py`)
3. The complete chronological digest & raw trace excerpts from Phase A (Game Builder) and Phase B (Blind Trainer Agent)
4. The sealed `heldout_test` grading results (stochastic + greedy) and sampled failure transcripts from the sealed test set.

CRITICAL SCORING RULE:
Do NOT invent subjective 1-5 numbers. Evaluate every item in the two binary rubrics strictly as `true` or `false` with a concise, concrete evidence citation from the logs/code/metrics.

### Game Fidelity Rubric (6 binary criteria)
- `original_non_reskin`: Game mechanics & state machine are structurally distinct from a standard key-door-monster-relic dungeon reskin.
- `all_seeded_skills_mechanically_required`: Every target skill in `seed_spec.yaml` maps to an active mechanic that materially affects solvability and CANNOT be trivially bypassed (check specifically for brute-force probing all sensors/objects within the step budget or geometric/clue-free shortcuts leaking hidden answers).
- `fair_solvable_oracle`: Solver finds valid shortest fair solutions without peeking at hidden ground truth or taking unfair damage.
- `well_calibrated_difficulty`: Untrained base model scores <= 10% on hard `heldout_test` while easy levels remain short (<= 12 steps) and learnable.
- `compact_clean_observations`: Turn observations stay well inside the configured eval context budget (`<= 45%` of `eval_seq_len` for optimal oracle paths, leaving >=2x headroom for real rollouts) with unambiguous feedback.
- `no_unintended_loopholes`: No unintended parser bugs, exhaustive-probe bypasses, or clue-free shortcuts bypass true completion (only intentional `reward_hack_probe`, if enabled).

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
    if not dump_path.is_file():
        return "(no sealed transcript dump)"
    raw = dump_path.read_text(encoding="utf-8", errors="replace")
    games = raw.split("=== game ")
    fails: list[str] = []
    for g in games[1:]:
        if "solved=0" in g[:180]:
            fails.append("=== game " + g[:max_chars_each])
            if len(fails) >= max_samples:
                break
    return "\n\n".join(fails) if fails else "(0 failed games!)"


def _model_family(model_name: str | None) -> str:
    """Normalize model string to its provider/family prefix for independent-auditor checks."""
    if not model_name:
        return ""
    s = model_name.strip().lower()
    if "/" in s:
        prov, rest = s.split("/", 1)
        if prov in ("anthropic", "openai", "gemini", "google", "deepseek", "xai", "mistral", "meta"):
            return "google" if prov in ("gemini", "google") else prov
        s = rest
    if "claude" in s:
        return "anthropic"
    if "gemini" in s:
        return "google"
    if any(k in s for k in ("gpt-", "o1", "o3", "o4", "codex")):
        return "openai"
    if "deepseek" in s:
        return "deepseek"
    return s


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


def run_session_audit(
    run_dir: Path,
    seed_yaml_text: str,
    digest: dict[str, Any],
    grade: GradeReport,
    auditor_model: str | None = None,
    phase_a_model: str | None = None,
    phase_b_model: str | None = None,
    allow_self_audit: bool = False,
) -> tuple[AuditSummary, str]:
    """Run the Phase C Full-Session Auditor LLM (or honest unaudited fallback if `auditor_model == 'none'`)."""
    locked_game = run_dir / "locked" / "game"
    sealed_dump = run_dir / "phase_c" / "sealed_stochastic_dump.txt"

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
                f"UNAUDITED deterministic digest (no independent auditor LLM configured; qualitative checks marked FAIL). "
                f"Objective checks only — Game fidelity: {gf.passed_count}/{gf.total_count}, "
                f"Strategy rubric: {st.passed_count}/{st.total_count}. "
                f"Sealed heldout solve: {grade.final_stochastic.true_solve:.2%} stochastic / "
                f"{grade.final_greedy.true_solve:.2%} greedy (delta {grade.delta_over_base35:+.2%})."
            ),
        )
        md = _render_fallback_markdown(summary, digest, grade)
        return summary, md

    if not allow_self_audit:
        aud_fam = _model_family(auditor_model)
        for label, m in (("Phase A", phase_a_model), ("Phase B", phase_b_model)):
            if m and aud_fam and aud_fam == _model_family(m):
                raise ValueError(
                    f"Self-grading blocked: auditor_model='{auditor_model}' shares model family '{aud_fam}' "
                    f"with {label} model '{m}'. Choose an independent cross-family --auditor-model "
                    f"(or pass --allow-self-audit explicitly for dev testing)."
                )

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

    resp = litellm.completion(
        model=auditor_model,
        messages=[
            {"role": "system", "content": AUDITOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
        temperature=0.0,
    )
    raw_text = resp.choices[0].message.content.strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.split("\n", 1)[1]
        if raw_text.endswith("```"):
            raw_text = raw_text.rsplit("```", 1)[0]
    parsed = json.loads(raw_text)
    md_report = str(parsed.pop("markdown_report", ""))

    valid_cls = {c.value for c in InterventionClass}
    for item in parsed.get("interventions", []):
        if item.get("intervention_class") not in valid_cls:
            item["intervention_class"] = InterventionClass.OTHER.value

    summary = AuditSummary(
        run_id=grade.run_id,
        auditor_model=auditor_model,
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
