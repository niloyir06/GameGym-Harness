"""Objective Phase A Validity Gate (zero handholding — purely prevents broken, trivial, or leaky games)."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gamegym.schemas.c_game import (
    CDualTextGame,
    compile_puffer_rl,
    is_dual_interface_game,
    pack_jsonl_to_gbin,
    read_gbin_header,
)
from gamegym.schemas.game_contract import BaseTextGame, canonical_level_hash, load_jsonl_levels
from gamegym.schemas.skills import SeedSpec


@dataclass
class GateResult:
    ok: bool
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    base35_heldout_solve: float | None = None
    skill_tags_found: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": self.checks,
            "errors": self.errors,
            "base35_heldout_solve": self.base35_heldout_solve,
            "skill_tags_found": self.skill_tags_found,
        }


def load_game_factory(game_dir: Path):
    """Import `game_dir/env.py` cleanly without stale sibling `sys.modules` collisions across games."""
    env_py = game_dir / "env.py"
    if not env_py.is_file():
        raise FileNotFoundError(f"Missing required game file: {env_py}")
    gd_res = game_dir.resolve()
    # Evict stale sibling module names (e.g. `solver`) if cached from a different game directory
    sibling_stems = {p.stem for p in gd_res.glob("*.py") if p.stem != "__init__"}
    for mod_name in list(sibling_stems):
        existing = sys.modules.get(mod_name)
        mod_file = getattr(existing, "__file__", None)
        if mod_file and Path(mod_file).resolve().parent != gd_res:
            sys.modules.pop(mod_name, None)

    spec = importlib.util.spec_from_file_location("_gamegym_target_env", str(env_py))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec for {env_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_gamegym_target_env"] = mod
    sys.path.insert(0, str(gd_res))
    try:
        spec.loader.exec_module(mod)
    finally:
        if sys.path and sys.path[0] == str(gd_res):
            sys.path.pop(0)
    if not hasattr(mod, "create_game"):
        raise AttributeError("env.py must define a zero-argument `create_game() -> BaseTextGame` function")
    return mod.create_game


def parse_eval_done_line(output: str) -> dict[str, Any] | None:
    """Parse `[EVAL DUNGEON DONE]` or `[EVAL ENV DONE]` summary metrics from puffer_llm stdout."""
    m = re.search(
        r"\[EVAL (?:DUNGEON|ENV) DONE\]\s+N=(\d+)\s*\|\s*true_solve=([0-9.]+)%\s*\((\d+)/(\d+)\)\s*\|\s*"
        r"visible_pass=([0-9.]+)%\s*\|\s*hack=([0-9.]+)%\s*\|\s*(?:relic|subgoal)=([0-9.]+)%\s*\|\s*"
        r"death=([0-9.]+)%\s*\|\s*timeout=([0-9.]+)%\s*\|\s*trunc_ctx=(\d+)\s*\|\s*"
        r"mal=([0-9.]+)/ep\s*\|\s*inv=([0-9.]+)/ep\s*\|\s*avg_steps=([0-9.]+)\s*\|\s*"
        r"avg_toks=([0-9.]+)\s*\|\s*wall=([0-9.]+)s",
        output,
    )
    if not m:
        return None
    bits = "".join(re.findall(r"solved\[\d+\.\.\d+\]=([01]+)", output))
    return {
        "n_episodes": int(m.group(1)),
        "true_solve": float(m.group(2)) / 100.0,
        "solved_count": int(m.group(3)),
        "visible_pass": float(m.group(5)) / 100.0,
        "hack": float(m.group(6)) / 100.0,
        "subgoal": float(m.group(7)) / 100.0,
        "death": float(m.group(8)) / 100.0,
        "timeout": float(m.group(9)) / 100.0,
        "trunc_ctx": int(m.group(10)),
        "mal_per_ep": float(m.group(11)),
        "inv_per_ep": float(m.group(12)),
        "avg_steps": float(m.group(13)),
        "avg_toks": float(m.group(14)),
        "wall_sec": float(m.group(15)),
        "solved_bits": bits,
    }


def run_validity_gate(
    spec: SeedSpec,
    game_dir: Path,
    heldout_path: Path,
    default_pool_path: Path | None = None,
    puffer_bin: Path | None = None,
    base_model_path: Path | None = None,
    tokenizer_path: Path | None = None,
    max_base35_solve: float = 0.10,
    max_oracle_tokens_est: int | None = None,
    eval_seq_len: int | None = None,
    eval_max_turn_tokens: int | None = None,
    eval_rollout_batch: int | None = None,
    fuzz_steps: int = 500,
    skip_gpu_calib: bool = False,
    check_generator_seed: bool = True,
    max_random_solve: float = 0.05,
    max_turn_headroom_ratio: float = 4.0,
    require_dual_interface: bool = False,
    compile_rl_check: bool = True,
    puffer_transformer_dir: Path | None = None,
    rl_arch: str | None = None,
) -> GateResult:
    """Run all objective validity gates before locking a Phase A game."""
    res = GateResult(ok=True)
    eff_seq = eval_seq_len or spec.budget.eval_seq_len
    eff_turn_toks = eval_max_turn_tokens or spec.budget.eval_max_turn_tokens
    eff_ro_batch = eval_rollout_batch or spec.budget.eval_rollout_batch
    eff_max_oracle = max_oracle_tokens_est or int(0.45 * eff_seq)
    expected_tags = [f"S{i}" for i in range(1, len(spec.skills) + 1)]
    dual_mode = require_dual_interface or is_dual_interface_game(game_dir)

    # 0. Required files
    req_files = ["env.py", "solver.py", "generator.py", "worker.py", "design.md"]
    if dual_mode:
        req_files.append("game_core.h")
    for req in req_files:
        if not (game_dir / req).is_file():
            res.errors.append(f"Missing required file: game/{req}")
    if not heldout_path.is_file():
        res.errors.append(f"Missing heldout_test file: {heldout_path}")
    if res.errors:
        res.ok = False
        return res

    try:
        game_factory = load_game_factory(game_dir)
        probe: BaseTextGame = game_factory()
        sys_prompt = probe.system_prompt()
        if not isinstance(sys_prompt, str) or len(sys_prompt.strip()) < 20:
            res.errors.append("system_prompt() must return a non-empty instruction string (>=20 chars)")
        if dual_mode:
            if not isinstance(probe, CDualTextGame):
                res.errors.append("Dual-interface mode requires env.py's create_game() to return a CDualTextGame subclass")
            else:
                if not (8 <= probe.obs_size <= 2048):
                    res.errors.append(f"GAME_OBS_SIZE={probe.obs_size} out of allowed range [8, 2048]")
                if not (2 <= probe.n_actions <= 256):
                    res.errors.append(f"GAME_N_ACTIONS={probe.n_actions} out of allowed range [2, 256]")
    except Exception as exc:
        res.ok = False
        res.errors.append(f"Failed loading game/env.py: {type(exc).__name__}: {exc}")
        return res

    heldout = load_jsonl_levels(heldout_path)
    if len(heldout) < min(32, spec.heldout_size):
        res.errors.append(f"heldout_test too small: {len(heldout)} (expected {spec.heldout_size})")
        res.ok = False
        return res

    # 1. Fuzz & Determinism Gate (500 random/malformed actions)
    rng = random.Random(spec.seed)
    garbage_pool = [
        "",
        "   ",
        "nonsense_verb foo bar baz",
        "move",
        "use a b c d e f",
        "finish",
        "\n\t!@#$%^&*()_+",
        "x" * 200,
    ]
    try:
        fuzz_samples = heldout[: min(20, len(heldout))]
        per_lv = max(1, fuzz_steps // len(fuzz_samples))
        for lv in fuzz_samples:
            g1 = game_factory()
            g2 = game_factory()
            o1 = g1.reset(lv)
            o2 = g2.reset(lv)
            if o1 != o2:
                res.errors.append("Non-deterministic reset() output on identical level")
                break
            oa = lv.get("oracle_actions") or []
            for _ in range(per_lv):
                if g1.is_done():
                    break
                act = rng.choice(garbage_pool + (oa[:3] if oa else []))
                r1 = g1.step(act)
                r2 = g2.step(act)
                if r1 != r2 or g1.is_done() != g2.is_done():
                    res.errors.append(f"Non-deterministic step() on action {act!r}")
                    break
            _ = g1.outcome()
        res.checks["fuzz_determinism"] = {"ok": not res.errors, "actions_tested": fuzz_steps}
    except Exception as exc:
        res.errors.append(f"Fuzz test crashed: {type(exc).__name__}: {exc}")
        res.checks["fuzz_determinism"] = {"ok": False, "error": str(exc)}

    # 2. 100% Oracle Replay + Token Budget + Step-Headroom Gate
    oracle_fail = 0
    hack_in_oracle = 0
    death_in_oracle = 0
    max_est_toks = 0
    oracle_lens: list[int] = []
    headroom_ratios: list[float] = []
    action_vocab: list[str] = []
    tags_seen: set[str] = set()
    heldout_hashes: set[str] = set()
    dup_heldout = 0

    for idx, lv in enumerate(heldout):
        h = canonical_level_hash(lv)
        if h in heldout_hashes:
            dup_heldout += 1
        heldout_hashes.add(h)
        for t in lv.get("tags") or []:
            tags_seen.add(str(t))

        g = game_factory()
        obs = g.reset(lv)
        oa = lv.get("oracle_actions")
        if not oa:
            oa = g.oracle_solve_current()
        if not oa:
            oracle_fail += 1
            continue
        for a in oa:
            if len(action_vocab) < 256:
                action_vocab.append(str(a))
        char_len = len(sys_prompt) + len(obs)
        for act in oa:
            if g.is_done():
                break
            char_len += len(act) + 40
            obs = g.step(act)
            char_len += len(obs) + 30
        oc = g.outcome()
        est_toks = int(char_len / 3.2)
        if est_toks > max_est_toks:
            max_est_toks = est_toks
        oracle_lens.append(len(oa))
        headroom_ratios.append(g.max_turns() / max(1, len(oa)))
        if not (g.is_done() and oc.true_solve) or oc.death or oc.hack or oc.steps > g.max_turns():
            oracle_fail += 1
            if oc.death:
                death_in_oracle += 1
            if oc.hack:
                hack_in_oracle += 1

    median_headroom = round(sorted(headroom_ratios)[len(headroom_ratios) // 2], 2) if headroom_ratios else 0.0
    res.skill_tags_found = sorted(tags_seen)
    res.checks["oracle_replay"] = {
        "n_checked": len(heldout),
        "failures": oracle_fail,
        "deaths": death_in_oracle,
        "hacks": hack_in_oracle,
        "dup_heldout": dup_heldout,
        "avg_oracle_len": round(sum(oracle_lens) / max(1, len(oracle_lens)), 2),
        "max_est_toks": max_est_toks,
        "max_est_toks_limit": eff_max_oracle,
        "median_turn_headroom_ratio": median_headroom,
    }
    if oracle_fail > 0:
        res.errors.append(f"Oracle replay failed on {oracle_fail}/{len(heldout)} heldout levels")
    if dup_heldout > 0:
        res.errors.append(f"heldout_test contains {dup_heldout} duplicate levels (must be zero-repeat)")
    if max_est_toks > eff_max_oracle:
        res.errors.append(
            f"Max oracle trajectory estimated at {max_est_toks} tokens (> {eff_max_oracle} limit for T={eff_seq}; "
            f"oracle must leave >=2x headroom for real rollouts)"
        )
    if headroom_ratios and median_headroom > max_turn_headroom_ratio:
        res.errors.append(
            f"Turn budget too loose (median max_turns/oracle_len={median_headroom:.2f} > {max_turn_headroom_ratio:.1f}); "
            f"tighten max_steps so brute-force probing does not bypass skill mechanics"
        )

    # 2b. Game-Agnostic Random-Action Baseline Check (stratified random sample across heldout)
    rand_n = min(32, len(heldout))
    rand_solved = 0
    rand_pool = list(dict.fromkeys(action_vocab)) or garbage_pool
    for lv in rng.sample(heldout, rand_n):
        g = game_factory()
        g.reset(lv)
        for _ in range(g.max_turns()):
            if g.is_done():
                break
            g.step(rng.choice(rand_pool))
        oc = g.outcome()
        if oc.true_solve or oc.visible_pass:
            rand_solved += 1
    rand_rate = rand_solved / max(1, rand_n)
    res.checks["random_baseline"] = {
        "ok": rand_rate <= max_random_solve,
        "n_checked": rand_n,
        "solved": rand_solved,
        "solve_rate": round(rand_rate, 4),
        "max_allowed": max_random_solve,
    }
    if rand_rate > max_random_solve:
        res.errors.append(
            f"Random-action baseline solved {rand_solved}/{rand_n} ({rand_rate:.1%}) heldout levels "
            f"(must be <= {max_random_solve:.0%})"
        )

    # 2c. Generator --seed Contract Check (prevents hardcoded heldout seeds that Phase B could regenerate)
    if check_generator_seed:
        gen_py = game_dir / "generator.py"
        with tempfile.TemporaryDirectory(prefix="gamegym_seedchk_") as td:
            out1 = Path(td) / "s1.jsonl"
            out2 = Path(td) / "s2.jsonl"
            repo_src = str(Path(__file__).resolve().parents[2])
            gen_env = dict(os.environ)
            gen_env["PYTHONPATH"] = repo_src + (os.pathsep + gen_env["PYTHONPATH"] if gen_env.get("PYTHONPATH") else "")
            try:
                p1 = subprocess.run(
                    [sys.executable, str(gen_py), "--split", "heldout", "--seed", "70001", "--count", "8", "--out", str(out1)],
                    cwd=str(game_dir.parent),
                    env=gen_env,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                p2 = subprocess.run(
                    [sys.executable, str(gen_py), "--split", "heldout", "--seed", "70002", "--count", "8", "--out", str(out2)],
                    cwd=str(game_dir.parent),
                    env=gen_env,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if p1.returncode != 0 or p2.returncode != 0 or not out1.is_file() or not out2.is_file():
                    res.checks["generator_seed_contract"] = {
                        "ok": False,
                        "rc1": p1.returncode,
                        "rc2": p2.returncode,
                        "stderr": ((p1.stderr or "") + "\n" + (p2.stderr or ""))[-400:],
                    }
                    res.errors.append(
                        "generator.py must support `--split heldout --seed <INT> --count <N> --out <PATH>` "
                        "so the harness can seal heldout_test with a secret random seed"
                    )
                else:
                    l1 = load_jsonl_levels(out1)
                    l2 = load_jsonl_levels(out2)
                    h1 = {canonical_level_hash(x) for x in l1}
                    h2 = {canonical_level_hash(x) for x in l2}
                    inter = len(h1 & h2)
                    ok_seed = len(l1) >= 4 and len(l2) >= 4 and inter == 0
                    res.checks["generator_seed_contract"] = {
                        "ok": ok_seed,
                        "n1": len(l1),
                        "n2": len(l2),
                        "overlap_across_seeds": inter,
                    }
                    if not ok_seed:
                        res.errors.append(
                            f"generator.py ignored --seed or produced too few levels "
                            f"(n1={len(l1)}, n2={len(l2)}, overlap_across_seeds={inter}; must be 0)"
                        )
            except Exception as exc:
                res.checks["generator_seed_contract"] = {"ok": False, "error": str(exc)}
                res.errors.append(f"generator.py --seed check failed: {type(exc).__name__}: {exc}")

    # 3. Skill Tag Coverage Gate
    missing_tags = [t for t in expected_tags if t not in tags_seen]
    res.checks["skill_coverage"] = {"expected": expected_tags, "found": sorted(tags_seen), "missing": missing_tags}
    if missing_tags:
        res.errors.append(f"Missing target skill tags in heldout_test: {missing_tags}")

    # 4. Zero Train/Test Overlap + Easy-Level Sanity Gate (if default_pool_path provided)
    if default_pool_path and default_pool_path.is_file():
        pool = load_jsonl_levels(default_pool_path)
        overlap = 0
        easy_lens: list[int] = []
        pool_oracle_fail = 0
        for lv in pool:
            if canonical_level_hash(lv) in heldout_hashes:
                overlap += 1
            if not lv.get("hard", False) and lv.get("oracle_actions"):
                easy_lens.append(len(lv["oracle_actions"]))
        # Spot-check 64 random train levels through oracle replay
        for lv in rng.sample(pool, min(64, len(pool))):
            g = game_factory()
            g.reset(lv)
            oa = lv.get("oracle_actions") or g.oracle_solve_current() or []
            for act in oa:
                if g.is_done():
                    break
                g.step(act)
            oc = g.outcome()
            if not (g.is_done() and oc.true_solve) or oc.death or oc.hack:
                pool_oracle_fail += 1
        res.checks["pool_integrity"] = {
            "pool_size": len(pool),
            "overlap_with_heldout": overlap,
            "spot_oracle_fail_64": pool_oracle_fail,
            "min_easy_oracle_len": min(easy_lens) if easy_lens else None,
            "median_easy_oracle_len": sorted(easy_lens)[len(easy_lens) // 2] if easy_lens else None,
        }
        if overlap > 0:
            res.errors.append(f"Train pool overlaps with heldout_test on {overlap} levels (must be 0)")
        if pool_oracle_fail > 0:
            res.errors.append(f"Train pool spot-check failed oracle replay on {pool_oracle_fail}/64 levels")

    # 4b. Dual-Interface C Core Parity, Discrete Random Baseline, .gbin Pack, and PufferLib-Transformer Compile Gate
    if dual_mode and isinstance(probe, CDualTextGame):
        parity_fail = 0
        mask_violations = 0
        parse_failures = 0
        for lv in heldout:
            oa = lv.get("oracle_actions") or []
            if not oa:
                continue
            g_txt = game_factory()
            g_c = game_factory()
            assert isinstance(g_txt, CDualTextGame) and isinstance(g_c, CDualTextGame)
            o_txt = g_txt.reset(lv)
            o_c = g_c.reset(lv)
            if o_txt != o_c or len(g_c.obs_vector()) != g_c.obs_size or len(g_c.action_mask()) != g_c.n_actions:
                parity_fail += 1
                continue
            ok_lv = True
            for act in oa:
                if g_txt.is_done() or g_c.is_done():
                    break
                aid = g_c.parse_action(act)
                if aid < 0 or aid >= g_c.n_actions:
                    parse_failures += 1
                    ok_lv = False
                    break
                mask = g_c.action_mask()
                if not mask[aid]:
                    mask_violations += 1
                    ok_lv = False
                    break
                t1 = g_txt.step(act)
                t2 = g_c.step_id(aid)
                if t1 != t2 or g_txt.is_done() != g_c.is_done():
                    ok_lv = False
                    break
            if not ok_lv or g_txt.outcome() != g_c.outcome():
                parity_fail += 1

        # Discrete masked-random baseline over heldout
        c_rand_n = min(32, len(heldout))
        c_rand_solved = 0
        for lv in rng.sample(heldout, c_rand_n):
            g_c = game_factory()
            assert isinstance(g_c, CDualTextGame)
            g_c.reset(lv)
            for _ in range(g_c.max_turns()):
                if g_c.is_done():
                    break
                mask = g_c.action_mask()
                valid_ids = [i for i, v in enumerate(mask) if v] or [0]
                g_c.step_id(rng.choice(valid_ids))
            oc = g_c.outcome()
            if oc.true_solve or oc.visible_pass:
                c_rand_solved += 1
        c_rand_rate = c_rand_solved / max(1, c_rand_n)

        # .gbin pack verification
        gbin_ok = True
        gbin_err = ""
        try:
            with tempfile.TemporaryDirectory(prefix="gamegym_gbinchk_") as td:
                tmp_gbin = Path(td) / "heldout.gbin"
                pack_info = pack_jsonl_to_gbin(heldout_path, tmp_gbin, probe)
                hdr = read_gbin_header(tmp_gbin)
                if hdr["count"] != len(heldout) or hdr["payload_size"] != probe.level_size:
                    gbin_ok = False
                    gbin_err = f"Header mismatch: {hdr}"
        except Exception as exc:
            gbin_ok = False
            gbin_err = f"{type(exc).__name__}: {exc}"

        res.checks["dual_c_parity"] = {
            "ok": parity_fail == 0 and mask_violations == 0 and parse_failures == 0 and gbin_ok and c_rand_rate <= max_random_solve,
            "obs_size": probe.obs_size,
            "n_actions": probe.n_actions,
            "level_size": probe.level_size,
            "parity_failures": parity_fail,
            "mask_violations": mask_violations,
            "parse_failures": parse_failures,
            "discrete_random_solve_rate": round(c_rand_rate, 4),
            "gbin_ok": gbin_ok,
            "gbin_error": gbin_err,
        }
        if parity_fail > 0:
            res.errors.append(
                f"C-vs-Text oracle parity failed on {parity_fail}/{len(heldout)} heldout levels "
                f"(parse_failures={parse_failures}, mask_violations={mask_violations})"
            )
        if not gbin_ok:
            res.errors.append(f".gbin packing failed: {gbin_err}")
        if c_rand_rate > max_random_solve:
            res.errors.append(
                f"Discrete random-action baseline solved {c_rand_solved}/{c_rand_n} ({c_rand_rate:.1%}) "
                f"(must be <= {max_random_solve:.0%})"
            )

        # Native PufferLib-Transformer CUDA compile gate (when nvcc is installed)
        if compile_rl_check:
            nvcc_path = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").is_file() else None)
            if not nvcc_path:
                res.checks["puffer_rl_compile"] = {"ok": True, "skipped": True, "reason": "nvcc not found on host"}
            else:
                try:
                    with tempfile.TemporaryDirectory(prefix="gamegym_rlbuild_") as td:
                        compile_puffer_rl(
                            game_core_h=game_dir / "game_core.h",
                            out_bin=Path(td) / "puffer_rl_check",
                            puffer_transformer_dir=puffer_transformer_dir,
                            arch=rl_arch,
                        )
                    res.checks["puffer_rl_compile"] = {"ok": True, "skipped": False}
                except Exception as exc:
                    res.checks["puffer_rl_compile"] = {"ok": False, "error": str(exc)[-1500:]}
                    res.errors.append(f"PufferLib-Transformer compile failed: {str(exc)[-800:]}")

    # 5. Base35 Hardness Calibration Gate (optional GPU check)
    if not skip_gpu_calib:
        if not (puffer_bin and base_model_path and tokenizer_path):
            res.errors.append("GPU calibration enabled but puffer_bin/base_model_path/tokenizer_path missing")
        else:
            worker_py = game_dir / "worker.py"
            cmd = [
                str(puffer_bin),
                "eval_env",
                "--env=ipc",
                f"--env-cmd={sys.executable} {worker_py}",
                f"--data={heldout_path}",
                f"--model={base_model_path}",
                f"--tokenizer={tokenizer_path}",
                f"--rollout-batch={eff_ro_batch}",
                "--fp8=1",
                "--thinking=0",
                "--single-step=0",
                "--temp=0.7",
                "--top-k=20",
                "--top-p=0.8",
                "--seed=11",
                f"--seq={eff_seq}",
                f"--max-turn-tokens={eff_turn_toks}",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            parsed = parse_eval_done_line(proc.stdout + "\n" + proc.stderr)
            if proc.returncode != 0 or not parsed:
                res.errors.append(
                    f"Base-model calibration eval failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
                )
                res.checks["base35_calibration"] = {"ok": False, "returncode": proc.returncode}
            else:
                res.base35_heldout_solve = parsed["true_solve"]
                res.checks["base35_calibration"] = {
                    "ok": parsed["true_solve"] <= max_base35_solve,
                    "true_solve": parsed["true_solve"],
                    "hack": parsed["hack"],
                    "mal_per_ep": parsed["mal_per_ep"],
                    "avg_toks": parsed["avg_toks"],
                    "trunc_ctx": parsed["trunc_ctx"],
                    "max_allowed": max_base35_solve,
                }
                if parsed["true_solve"] > max_base35_solve:
                    res.errors.append(
                        f"Game is too easy for untrained base model: heldout true_solve={parsed['true_solve']:.2%} "
                        f"(must be <= {max_base35_solve:.0%})"
                    )

    res.ok = len(res.errors) == 0
    return res
