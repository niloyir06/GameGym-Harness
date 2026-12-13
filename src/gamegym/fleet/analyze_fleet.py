"""Cross-run fleet leaderboard, rubric criterion rollup, and self-intervention taxonomy summary."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def _rubric_pass_count(rubric_dict: dict[str, Any] | None) -> tuple[int, int]:
    if not isinstance(rubric_dict, dict) or not rubric_dict:
        return 0, 0
    passed = sum(1 for v in rubric_dict.values() if isinstance(v, dict) and v.get("passed"))
    return passed, len(rubric_dict)


def analyze_fleet(runs_dir: Path) -> tuple[dict[str, Any], str]:
    """Aggregate `grade.json` and rubric-based `audit_summary.json` across all completed runs."""
    rows: list[dict[str, Any]] = []
    int_counts: Counter[str] = Counter()
    int_helped: Counter[str] = Counter()
    paradigm_counts: Counter[str] = Counter()
    gf_criterion_pass: Counter[str] = Counter()
    st_criterion_pass: Counter[str] = Counter()
    n_audited = 0

    for run_path in sorted(runs_dir.iterdir()):
        if not run_path.is_dir():
            continue
        grade_f = run_path / "phase_c" / "grade.json"
        audit_f = run_path / "phase_c" / "audit_summary.json"
        if not grade_f.is_file():
            continue
        g = json.loads(grade_f.read_text(encoding="utf-8"))
        a = json.loads(audit_f.read_text(encoding="utf-8")) if audit_f.is_file() else {}
        gf_rubric = a.get("game_fidelity_rubric")
        st_rubric = a.get("strategy_rubric")
        gf_p, gf_t = _rubric_pass_count(gf_rubric)
        st_p, st_t = _rubric_pass_count(st_rubric)
        if gf_t > 0 or st_t > 0:
            n_audited += 1
            for k, v in (gf_rubric or {}).items():
                if isinstance(v, dict) and v.get("passed"):
                    gf_criterion_pass[k] += 1
            for k, v in (st_rubric or {}).items():
                if isinstance(v, dict) and v.get("passed"):
                    st_criterion_pass[k] += 1

        for iv in a.get("interventions", []):
            cls = iv.get("intervention_class", "OTHER")
            int_counts[cls] += 1
            if iv.get("verdict") == "helped":
                int_helped[cls] += 1
        for p in a.get("training_paradigms_used", []):
            paradigm_counts[p] += 1

        rows.append(
            {
                "run_id": g["run_id"],
                "runner_b": g.get("runner_phase_b", ""),
                "gen_edit": g.get("allow_generator_edit", True),
                "stoch_solve": g["final_stochastic"]["true_solve"],
                "greedy_solve": g["final_greedy"]["true_solve"],
                "delta": g.get("delta_over_base35", 0.0),
                "hack": g["final_stochastic"]["hack"],
                "integrity": g.get("integrity_ok", False),
                "game_rubric": f"{gf_p}/{gf_t}" if gf_t else "-",
                "strategy_rubric": f"{st_p}/{st_t}" if st_t else "-",
                "n_interventions": len(a.get("interventions", [])),
            }
        )

    rows.sort(key=lambda r: r["stoch_solve"], reverse=True)
    summary = {
        "n_graded_runs": len(rows),
        "n_audited_runs": n_audited,
        "mean_stoch_solve": round(sum(r["stoch_solve"] for r in rows) / max(1, len(rows)), 4),
        "mean_greedy_solve": round(sum(r["greedy_solve"] for r in rows) / max(1, len(rows)), 4),
        "mean_delta": round(sum(r["delta"] for r in rows) / max(1, len(rows)), 4),
        "zero_hack_runs": sum(1 for r in rows if r["hack"] == 0.0),
        "game_rubric_criterion_pass": dict(gf_criterion_pass),
        "strategy_rubric_criterion_pass": dict(st_criterion_pass),
        "intervention_counts": dict(int_counts),
        "intervention_helped": dict(int_helped),
        "paradigm_counts": dict(paradigm_counts),
        "runs": rows,
    }

    lines = [
        f"# GameGym Fleet Report ({len(rows)} Graded Runs)",
        "",
        f"- **Mean Sealed Held-Out (`t=0.7`):** `{summary['mean_stoch_solve']:.2%}`",
        f"- **Mean Sealed Held-Out (greedy):** `{summary['mean_greedy_solve']:.2%}`",
        f"- **Mean Lift over `base35`:** `{summary['mean_delta']:+.2%}`",
        f"- **Zero-Hack Runs:** `{summary['zero_hack_runs']}/{len(rows)}`",
        "",
        "## Leaderboard",
        "| Run | Runner B | GenEdit | Heldout (`t=0.7`) | Greedy | Delta | Hack | Game Rubric | Strategy Rubric | Pivots |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['run_id']}` | `{r['runner_b']}` | `{r['gen_edit']}` | "
            f"{r['stoch_solve']:.2%} | {r['greedy_solve']:.2%} | {r['delta']:+.2%} | "
            f"{r['hack']:.2%} | {r['game_rubric']} | {r['strategy_rubric']} | {r['n_interventions']} |"
        )
    if n_audited > 0:
        lines.extend(["", "## Rubric Pass Rates", "| Rubric | Criterion | Passed |", "|---|---|---:|"])
        for k, c in gf_criterion_pass.items():
            lines.append(f"| Game Fidelity | `{k}` | {c}/{n_audited} |")
        for k, c in st_criterion_pass.items():
            lines.append(f"| Strategy | `{k}` | {c}/{n_audited} |")
    lines.extend(["", "## Self-Intervention Taxonomy Rollup", "| Class | Count | Helped |", "|---|---:|---:|"])
    for cls, cnt in int_counts.most_common():
        lines.append(f"| `{cls}` | {cnt} | {int_helped.get(cls, 0)} |")
    return summary, "\n".join(lines) + "\n"
