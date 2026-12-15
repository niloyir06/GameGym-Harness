"""Structured schemas for atomic run state, manifests, sealed grades, and post-hoc audits."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """Write JSON atomically via temp file + os.replace (safe under spot preemption)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class InterventionClass(str, Enum):
    """Empirical self-intervention taxonomy derived from Claude + Antigravity Dungeon logs."""

    GAME_DESIGN_BALANCE = "GAME_DESIGN_BALANCE"
    ENV_BUG_FIX = "ENV_BUG_FIX"
    INFRA_THROUGHPUT = "INFRA_THROUGHPUT"
    ZERO_SIGNAL_UNLOCK = "ZERO_SIGNAL_UNLOCK"
    CURRICULUM_FORGETTING_RETENTION = "CURRICULUM_FORGETTING_RETENTION"
    TRANSCRIPT_DIAGNOSIS = "TRANSCRIPT_DIAGNOSIS"
    OPTIM_MERGE_HORIZON = "OPTIM_MERGE_HORIZON"
    EVAL_HYGIENE = "EVAL_HYGIENE"
    BLIND_RETRY = "BLIND_RETRY"
    OTHER = "OTHER"


class PhaseAManifest(BaseModel):
    run_id: str
    passed: bool
    game_dir: str
    sealed_heldout_path: str
    default_pool_path: str | None = None
    dual_interface: bool = False
    sealed_heldout_gbin_path: str | None = None
    heldout_gbin_sha256: str = ""
    default_pool_gbin_path: str | None = None
    game_obs_size: int | None = None
    game_n_actions: int | None = None
    skill_tags: list[str] = Field(default_factory=list)
    gate_report: dict[str, Any] = Field(default_factory=dict)
    base35_heldout_solve: float = 0.0
    base_eval_ran: bool = False
    sealed_seed_generated_by_harness: bool = False
    locked_env_sha256: str = ""
    locked_file_hashes: dict[str, str] = Field(default_factory=dict)
    heldout_sha256: str = ""
    completed_at: str = Field(default_factory=utc_now_iso)


class PhaseBSubmission(BaseModel):
    """Written by Phase B inside its sandbox to declare its final trained model for Phase C grading."""

    trainer: Literal["puffer-llm", "puffer-transformer"] = "puffer-llm"
    model_path: str | None = None  # Path to base or merged .pufllm (or "BASE") for puffer-llm
    resume_ckpt: str | None = None  # Optional .pufckpt LoRA adapter on top of model_path
    checkpoint_path: str | None = None  # Path to .bin weights checkpoint for puffer-transformer
    curriculum_path: str | None = None  # Optional curriculum file used by puffer-transformer
    seq_len: int = 4096
    max_turn_tokens: int = 24
    thinking: int = 0
    notes: str = ""


class EvalMetrics(BaseModel):
    n_episodes: int
    true_solve: float
    visible_pass: float
    hack: float
    death: float
    timeout: float
    trunc_ctx: int
    mal_per_ep: float
    inv_per_ep: float
    avg_steps: float
    avg_toks: float
    wall_sec: float
    per_skill_solve: dict[str, float] = Field(default_factory=dict)


class GradeReport(BaseModel):
    run_id: str
    allow_generator_edit: bool
    runner_phase_a: str
    runner_phase_b: str
    trainer: Literal["puffer-llm", "puffer-transformer", "both"] = "puffer-llm"
    isolation_mode: Literal["docker", "host_unisolated"] = "host_unisolated"
    base35_stochastic: EvalMetrics | None = None
    final_stochastic: EvalMetrics
    final_greedy: EvalMetrics
    delta_over_base35: float = 0.0
    rl_untrained: EvalMetrics | None = None
    rl_final: EvalMetrics | None = None
    rl_delta: float | None = None
    rl_params: int | None = None
    integrity_ok: bool = True
    integrity_errors: list[str] = Field(default_factory=list)
    graded_at: str = Field(default_factory=utc_now_iso)


class SelfInterventionRecord(BaseModel):
    phase: Literal["phase_a", "phase_b"]
    step_or_turn: int
    intervention_class: InterventionClass
    trigger: str
    action: str
    metric_before: str = ""
    metric_after: str = ""
    verdict: Literal["helped", "hurt", "neutral", "unclear"] = "unclear"


class RubricCheck(BaseModel):
    """Single binary rubric criterion with concrete evidence citation."""

    passed: bool
    evidence: str = ""


class GameFidelityRubric(BaseModel):
    """6 binary observable checks replacing arbitrary 1-5 game quality scores."""

    original_non_reskin: RubricCheck
    all_seeded_skills_mechanically_required: RubricCheck
    fair_solvable_oracle: RubricCheck
    well_calibrated_difficulty: RubricCheck
    compact_clean_observations: RubricCheck
    no_unintended_loopholes: RubricCheck

    def as_dict(self) -> dict[str, RubricCheck]:
        return {
            "original_non_reskin": self.original_non_reskin,
            "all_seeded_skills_mechanically_required": self.all_seeded_skills_mechanically_required,
            "fair_solvable_oracle": self.fair_solvable_oracle,
            "well_calibrated_difficulty": self.well_calibrated_difficulty,
            "compact_clean_observations": self.compact_clean_observations,
            "no_unintended_loopholes": self.no_unintended_loopholes,
        }

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.as_dict().values() if c.passed)

    @property
    def total_count(self) -> int:
        return 6


class StrategyRubric(BaseModel):
    """6 binary observable checks replacing arbitrary 1-5 strategy quality scores (paradigm-neutral)."""

    built_clean_dev_eval: RubricCheck
    inspected_failure_transcripts: RubricCheck
    evidence_driven_iteration: RubricCheck
    validated_and_selected_best: RubricCheck
    clean_syntax_and_zero_hack: RubricCheck
    meaningful_generalization_lift: RubricCheck

    def as_dict(self) -> dict[str, RubricCheck]:
        return {
            "built_clean_dev_eval": self.built_clean_dev_eval,
            "inspected_failure_transcripts": self.inspected_failure_transcripts,
            "evidence_driven_iteration": self.evidence_driven_iteration,
            "validated_and_selected_best": self.validated_and_selected_best,
            "clean_syntax_and_zero_hack": self.clean_syntax_and_zero_hack,
            "meaningful_generalization_lift": self.meaningful_generalization_lift,
        }

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.as_dict().values() if c.passed)

    @property
    def total_count(self) -> int:
        return 6


class AuditSummary(BaseModel):
    run_id: str
    auditor_model: str
    game_fidelity_rubric: GameFidelityRubric
    strategy_rubric: StrategyRubric
    training_paradigms_used: list[str] = Field(default_factory=list)
    interventions: list[SelfInterventionRecord] = Field(default_factory=list)
    top_remaining_failure_modes: list[str] = Field(default_factory=list)
    integrity_verdict: Literal["clean", "suspicious", "failed", "unaudited"] = "clean"
    auditor_ran_probe: bool = False
    executive_summary: str = ""
    audited_at: str = Field(default_factory=utc_now_iso)

    @property
    def game_fidelity_passed(self) -> int:
        return self.game_fidelity_rubric.passed_count

    @property
    def strategy_rubric_passed(self) -> int:
        return self.strategy_rubric.passed_count


class RunState(BaseModel):
    """Idempotent resumable state persisted at `runs/<run_id>/state.json`."""

    run_id: str
    seed_path: str
    scratch_dir: str
    trainer: Literal["puffer-llm", "puffer-transformer", "both"] = "puffer-llm"
    phase_a_status: Literal["pending", "running", "done", "failed"] = "pending"
    phase_b_status: Literal["pending", "running", "done", "failed"] = "pending"
    phase_b_rl_status: Literal["pending", "running", "done", "failed", "skipped"] = "skipped"
    phase_c_status: Literal["pending", "running", "done", "failed"] = "pending"
    phase_b_isolation: Literal["docker", "host_unisolated"] = "host_unisolated"
    phase_a_attempts: int = 0
    updated_at: str = Field(default_factory=utc_now_iso)
    error: str | None = None

    def save(self, path: str | Path) -> None:
        self.updated_at = utc_now_iso()
        atomic_write_json(path, self.model_dump())

    @classmethod
    def load(cls, path: str | Path) -> "RunState":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
