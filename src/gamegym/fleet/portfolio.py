"""Farthest-point skill-portfolio generator for N=1..1000 structurally diverse text games."""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path

from gamegym.schemas.skills import SKILL_FAMILIES, SKILL_TAXONOMY, ComputeBudget, SeedSpec, SkillWeight


def _vectorize(skill_weights: dict[str, float], skill_index: dict[str, int]) -> list[float]:
    v = [0.0] * len(skill_index)
    for sid, w in skill_weights.items():
        v[skill_index[sid]] = w
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def generate_portfolio(
    n: int,
    seed: int = 42,
    min_skills: int = 3,
    max_skills: int = 5,
    allow_generator_edit: bool = True,
    heldout_size: int = 512,
    default_pool_size: int = 12000,
    budget: ComputeBudget | None = None,
) -> list[SeedSpec]:
    """Generate `n` maximally spread skill-profile SeedSpecs via farthest-point sampling."""
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = random.Random(seed)
    all_ids = [s.id for s in SKILL_TAXONOMY]
    skill_index = {sid: i for i, sid in enumerate(all_ids)}
    by_family: dict[str, list[str]] = {f: [] for f in SKILL_FAMILIES}
    for s in SKILL_TAXONOMY:
        by_family[s.family].append(s.id)

    # Build a rich candidate pool of multi-family skill profiles (capped so N=1000 stays <2s)
    cand_target = min(max(n * 8, 2500), 6000)
    candidates: list[tuple[dict[str, float], list[float], frozenset[str]]] = []
    seen_sets: set[frozenset[str]] = set()
    attempts = 0
    while len(candidates) < cand_target and attempts < cand_target * 10:
        attempts += 1
        k = rng.randint(min_skills, max_skills)
        # Ensure at least min(k, 3) distinct skill families so games aren't mono-dimensional
        fams = rng.sample(list(SKILL_FAMILIES), min(k, len(SKILL_FAMILIES)))
        chosen: list[str] = []
        for f in fams[: min(k, 3)]:
            chosen.append(rng.choice(by_family[f]))
        remaining = [sid for sid in all_ids if sid not in chosen]
        chosen.extend(rng.sample(remaining, k - len(chosen)))
        fset = frozenset(chosen)
        if fset in seen_sets and len(seen_sets) < 15000:
            continue
        seen_sets.add(fset)
        # Asymmetric weights emphasizing 1-2 dominant skills
        raw_w = sorted([rng.uniform(0.15, 1.0) for _ in range(k)], reverse=True)
        tot = sum(raw_w)
        sw_map = {sid: round(w / tot, 3) for sid, w in zip(chosen, raw_w)}
        candidates.append((sw_map, _vectorize(sw_map, skill_index), fset))

    # Farthest-point greedy selection with marginal-coverage tie-breaking
    selected_idx: list[int] = [0]
    min_dist = [1.0 - _cosine(candidates[0][1], c[1]) for c in candidates]
    skill_counts: Counter[str] = Counter(candidates[0][0].keys())

    while len(selected_idx) < n:
        best_i = -1
        best_score = -1.0
        for i, (sw_map, _, _) in enumerate(candidates):
            if min_dist[i] <= 0.0:
                continue
            # Slight balance bonus for under-represented skills across the portfolio
            rarity = sum(1.0 / (1.0 + skill_counts[s]) for s in sw_map) / len(sw_map)
            score = min_dist[i] + 0.15 * rarity
            if score > best_score:
                best_score = score
                best_i = i
        if best_i < 0:
            break
        selected_idx.append(best_i)
        vec_new = candidates[best_i][1]
        for s in candidates[best_i][0]:
            skill_counts[s] += 1
        min_dist[best_i] = 0.0
        for i, (_, vec_i, _) in enumerate(candidates):
            if min_dist[i] > 0.0:
                d = 1.0 - _cosine(vec_new, vec_i)
                if d < min_dist[i]:
                    min_dist[i] = d

    specs: list[SeedSpec] = []
    width = max(3, len(str(n)))
    for rank, ci in enumerate(selected_idx, 1):
        sw_map = candidates[ci][0]
        sw_list = [SkillWeight(skill=s, weight=w) for s, w in sw_map.items()]
        specs.append(
            SeedSpec(
                run_id=f"game_{rank:0{width}d}",
                seed=seed * 100003 + rank * 7919,
                skills=sw_list,
                theme_hint=None,
                reward_hack_probe=True,
                heldout_size=heldout_size,
                default_pool_size=default_pool_size,
                allow_generator_edit=allow_generator_edit,
                budget=budget or ComputeBudget(),
            )
        )
    return specs


def portfolio_diversity_report(specs: list[SeedSpec]) -> dict:
    """Compute diversity & coverage diagnostics across a generated portfolio."""
    all_ids = [s.id for s in SKILL_TAXONOMY]
    sidx = {sid: i for i, sid in enumerate(all_ids)}
    vecs = [_vectorize(sp.normalized_weights(), sidx) for sp in specs]
    skill_counts: Counter[str] = Counter()
    fam_counts: Counter[str] = Counter()
    by_id = {s.id: s.family for s in SKILL_TAXONOMY}
    exact_sets = set()
    for sp in specs:
        exact_sets.add(frozenset(sw.skill for sw in sp.skills))
        for sw in sp.skills:
            skill_counts[sw.skill] += 1
            fam_counts[by_id[sw.skill]] += 1

    # Sample pairwise cosine similarities if N is large
    max_cos = 0.0
    sum_cos = 0.0
    pairs = 0
    if len(vecs) <= 250:
        for i, j in itertools.combinations(range(len(vecs)), 2):
            c = _cosine(vecs[i], vecs[j])
            sum_cos += c
            if c > max_cos:
                max_cos = c
            pairs += 1
    else:
        rng = random.Random(0)
        for _ in range(10000):
            i, j = rng.sample(range(len(vecs)), 2)
            c = _cosine(vecs[i], vecs[j])
            sum_cos += c
            if c > max_cos:
                max_cos = c
            pairs += 1

    return {
        "n_specs": len(specs),
        "unique_skill_sets": len(exact_sets),
        "mean_pairwise_cosine": round(sum_cos / max(1, pairs), 4),
        "max_pairwise_cosine": round(max_cos, 4),
        "min_skill_count": min(skill_counts.get(sid, 0) for sid in all_ids),
        "max_skill_count": max(skill_counts.get(sid, 0) for sid in all_ids),
        "family_counts": dict(fam_counts),
        "skill_counts": {sid: skill_counts.get(sid, 0) for sid in all_ids},
    }


def write_portfolio(specs: list[SeedSpec], out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for sp in specs:
        sp.save_yaml(out / f"{sp.run_id}.yaml")
    rep = portfolio_diversity_report(specs)
    (out / "portfolio_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
