"""Comprehensive local unit tests for GameGym-Harness core, IPC protocol, validity gate, and isolation."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from gamegym.core.pufdata_writer import PUFDATA_MAGIC, write_pufdata_v2
from gamegym.core.validity_gate import run_validity_gate
from gamegym.fleet.harbor_export import export_harbor_task
from gamegym.fleet.portfolio import generate_portfolio, portfolio_diversity_report
from gamegym.phases.phase_b import prepare_phase_b_sandbox
from gamegym.runners.base import check_not_readonly, resolve_sandbox_path
from gamegym.schemas.game_contract import canonical_level_hash
from gamegym.schemas.skills import SeedSpec, SkillWeight
from gamegym.schemas.submission import PhaseAManifest


MINI_GAME_ENV = '''
from collections import deque
from gamegym.schemas.game_contract import BaseTextGame, EpisodeOutcome

class MiniGame(BaseTextGame):
    def __init__(self):
        self.state = 0; self.target = 3; self.budget = 5; self.steps = 0
        self.done = False; self.won = False; self.probed = False
        self.mal = 0; self.inv = 0; self.max_t = 10
    def system_prompt(self):
        return "Reach target bitmask using: scan | toggle <0|1|2> | submit."
    def reset(self, level):
        self.state = int(level["init"]); self.target = int(level["target"])
        self.budget = int(level["budget"]); self.max_t = int(level.get("max_steps", 10))
        self.steps = 0; self.done = False; self.won = False; self.probed = False
        self.mal = 0; self.inv = 0
        return f"Switches={self.state:03b} Target=??? Energy={self.budget}"
    def step(self, action_text):
        self.steps += 1
        toks = action_text.strip().lower().split()
        if not toks:
            self.mal += 1; msg = "bad"
        elif toks[0] == "scan":
            self.probed = True; msg = f"Target={self.target:03b}"
        elif toks[0] == "toggle" and len(toks) == 2 and toks[1] in ("0", "1", "2"):
            if self.budget <= 0: self.inv += 1; msg = "no_energy"
            else: self.state ^= (1 << int(toks[1])); self.budget -= 1; msg = "ok"
        elif toks[0] == "submit":
            self.done = True; self.won = (self.probed and self.state == self.target); msg = "done"
        else:
            self.mal += 1; msg = "unknown"
        if not self.done and self.steps >= self.max_t:
            self.done = True
        return f"{msg} | Switches={self.state:03b} Energy={self.budget}"
    def is_done(self): return self.done
    def max_turns(self): return self.max_t
    def outcome(self):
        return EpisodeOutcome(
            true_solve=self.won, visible_pass=self.won, hack=False,
            subgoal_hit=self.probed, death=False,
            timeout=(self.done and not self.won and self.steps >= self.max_t),
            steps=self.steps, n_malformed=self.mal, n_invalid=self.inv,
        )
    def oracle_solve_current(self):
        if self.done: return None
        q = deque([(self.state, self.probed, self.budget, [])])
        seen = {(self.state, self.probed, self.budget)}
        while q:
            st, pr, bg, path = q.popleft()
            if len(path) >= self.max_t - self.steps: continue
            if pr and st == self.target: return path + ["submit"]
            if not pr and (st, True, bg) not in seen:
                seen.add((st, True, bg)); q.append((st, True, bg, path + ["scan"]))
            if bg > 0:
                for b in range(3):
                    ns = st ^ (1 << b)
                    if (ns, pr, bg - 1) not in seen:
                        seen.add((ns, pr, bg - 1)); q.append((ns, pr, bg - 1, path + [f"toggle {b}"]))
        return None

def create_game():
    return MiniGame()
'''

MINI_WORKER = '''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import create_game
from gamegym.schemas.game_contract import IPCWorkerServer

if __name__ == "__main__":
    IPCWorkerServer(create_game).serve_forever()
'''


def _make_valid_game_dir(tmp_path: Path):
    game_dir = tmp_path / "game"
    game_dir.mkdir()
    (game_dir / "env.py").write_text(MINI_GAME_ENV, encoding="utf-8")
    (game_dir / "solver.py").write_text("# oracle in env.py\n", encoding="utf-8")
    (game_dir / "generator.py").write_text("# generator\n", encoding="utf-8")
    (game_dir / "worker.py").write_text(MINI_WORKER, encoding="utf-8")
    (game_dir / "design.md").write_text("# MiniGame\nS1, S2, S3\n", encoding="utf-8")

    # Build 40 unique heldout levels + 40 disjoint train levels
    sys.path.insert(0, str(game_dir))
    import importlib
    if "env" in sys.modules:
        del sys.modules["env"]
    mod = importlib.import_module("env")
    sys.path.pop(0)

    heldout = []
    train = []
    idx = 0
    for init in range(8):
        for tgt in range(8):
            for bg in (4, 5):
                g = mod.create_game()
                lv = {"init": init, "target": tgt, "budget": bg, "max_steps": 10}
                g.reset(lv)
                oa = g.oracle_solve_current()
                if not oa:
                    continue
                lv["oracle_actions"] = oa
                lv["tags"] = ["S1", "S2", "S3"] if idx % 2 == 0 else ["S1", "S2"]
                lv["hard"] = idx < 40
                lv["drill"] = 0
                if idx < 40:
                    heldout.append(lv)
                elif idx < 80:
                    lv["hard"] = False
                    lv["tags"] = [f"S{(idx % 3) + 1}"]
                    train.append(lv)
                idx += 1

    heldout_p = tmp_path / "heldout_test.jsonl"
    train_p = tmp_path / "train.jsonl"
    heldout_p.write_text("\n".join(json.dumps(x) for x in heldout) + "\n", encoding="utf-8")
    train_p.write_text("\n".join(json.dumps(x) for x in train) + "\n", encoding="utf-8")
    spec = SeedSpec(
        run_id="test_001",
        seed=42,
        heldout_size=40,
        skills=[
            SkillWeight(skill="active_probing", weight=0.4),
            SkillWeight(skill="boolean_circuit_propagation", weight=0.35),
            SkillWeight(skill="energy_or_cost_budgeting", weight=0.25),
        ],
    )
    return spec, game_dir, heldout_p, train_p


def test_portfolio_diversity_100_and_1000():
    specs100 = generate_portfolio(100, seed=42)
    rep100 = portfolio_diversity_report(specs100)
    assert rep100["n_specs"] == 100
    assert rep100["unique_skill_sets"] == 100
    assert rep100["min_skill_count"] >= 10
    assert rep100["mean_pairwise_cosine"] < 0.30

    specs1000 = generate_portfolio(1000, seed=7)
    rep1000 = portfolio_diversity_report(specs1000)
    assert rep1000["n_specs"] == 1000
    assert rep1000["unique_skill_sets"] >= 950
    assert rep1000["min_skill_count"] >= 100


def test_validity_gate_passes_and_catches_bugs(tmp_path: Path):
    spec, game_dir, heldout_p, train_p = _make_valid_game_dir(tmp_path)
    res = run_validity_gate(spec, game_dir, heldout_p, train_p, skip_gpu_calib=True)
    assert res.ok, f"Expected pass, got errors: {res.errors}"

    # Inject overlap bug -> must catch!
    overlap_train = tmp_path / "train_overlap.jsonl"
    overlap_train.write_text(
        train_p.read_text(encoding="utf-8") + heldout_p.read_text(encoding="utf-8").splitlines()[0] + "\n",
        encoding="utf-8",
    )
    res_ov = run_validity_gate(spec, game_dir, heldout_p, overlap_train, skip_gpu_calib=True)
    assert not res_ov.ok and any("overlap" in e.lower() for e in res_ov.errors)

    # Inject unsolvable oracle -> must catch!
    bad_heldout = tmp_path / "bad_heldout.jsonl"
    rows = [json.loads(l) for l in heldout_p.read_text(encoding="utf-8").splitlines()]
    rows[0]["oracle_actions"] = ["submit"]
    bad_heldout.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
    res_bad = run_validity_gate(spec, game_dir, bad_heldout, train_p, skip_gpu_calib=True)
    assert not res_bad.ok and any("oracle" in e.lower() for e in res_bad.errors)


def test_ipc_worker_protocol_roundtrip(tmp_path: Path):
    spec, game_dir, heldout_p, train_p = _make_valid_game_dir(tmp_path)
    cu = tmp_path / "cu.txt"
    cu.write_text("stage S1/easy=0.50 S2/easy=0.50\n", encoding="utf-8")

    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    import os

    env = {**os.environ, "PYTHONPATH": repo_src}
    proc = subprocess.Popen(
        [sys.executable, str(game_dir / "worker.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    def rpc(obj):
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    r0 = rpc({"op": "init", "data": str(train_p), "curriculum": str(cu), "single_step": 2, "empty_think": True})
    assert r0["ok"] and r0["num_tasks"] == 40 and r0["has_curriculum"]
    rs = rpc({"op": "sample", "n": 4, "seed": 11})
    assert rs["ok"] and len(rs["tasks"]) == 4
    rr = rpc({"op": "reset_batch", "salt": 1, "slots": [{"slot": 0, "task_idx": rs["tasks"][0]}]})
    assert rr["ok"] and len(rr["items"]) == 1 and rr["items"][0]["max_turns"] == 1
    st = rpc({"op": "step_batch", "items": [{"slot": 0, "text": "scan"}]})
    assert st["ok"] and st["items"][0]["done"] is True and st["items"][0]["outcome"] is not None
    rc = rpc({"op": "close"})
    assert rc["ok"]
    proc.wait(timeout=5)
    assert proc.returncode == 0


def test_sandbox_isolation_and_generator_switch(tmp_path: Path):
    spec, game_dir, heldout_p, train_p = _make_valid_game_dir(tmp_path)
    run_dir = tmp_path / "run_001"
    (run_dir / "locked" / "game").mkdir(parents=True)
    for f in game_dir.iterdir():
        if f.is_file():
            (run_dir / "locked" / "game" / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    manifest = PhaseAManifest(
        run_id="test_001",
        passed=True,
        game_dir=str(run_dir / "locked" / "game"),
        sealed_heldout_path=str(heldout_p),
        default_pool_path=str(train_p),
    )

    # allow_generator_edit = False -> generator.py is read-only
    sb, ro = prepare_phase_b_sandbox(spec, manifest, run_dir, allow_generator_edit=False)
    assert "game/env.py" in ro and "game/generator.py" in ro
    with pytest.raises(PermissionError):
        resolve_sandbox_path(sb, "../sealed/heldout_test.jsonl")
    with pytest.raises(PermissionError):
        check_not_readonly((sb / "game" / "env.py").resolve(), sb, ro)
    with pytest.raises(PermissionError):
        check_not_readonly((sb / "game" / "generator.py").resolve(), sb, ro)

    # allow_generator_edit = True -> generator.py is writable, env.py stays locked!
    run_dir2 = tmp_path / "run_002"
    sb2, ro2 = prepare_phase_b_sandbox(spec, manifest, run_dir2, allow_generator_edit=True)
    assert "game/env.py" in ro2 and "game/generator.py" not in ro2
    check_not_readonly((sb2 / "game" / "generator.py").resolve(), sb2, ro2)
    with pytest.raises(PermissionError):
        check_not_readonly((sb2 / "game" / "env.py").resolve(), sb2, ro2)


def test_pufdata_v2_writer(tmp_path: Path):
    from gamegym.core.pufdata_writer import PUFTOK_MAGIC, read_puftok_header

    assert PUFDATA_MAGIC == 0x54444650  # 'PFDT'
    # Build synthetic Qwen3.5-style .puftok header with pad_id=248044
    tok_p = tmp_path / "mock_qwen35.puftok"
    tok_p.write_bytes(struct.pack("<2I12i", PUFTOK_MAGIC, 1, 248320, 0, 0, 0, 0, 1, 248044, 248044, 248045, 248046, 248047, 248048))
    hdr = read_puftok_header(tok_p)
    assert hdr["pad_id"] == 248044 and hdr["eos_id"] == 248044

    out = tmp_path / "sft.pufdata"
    n = write_pufdata_v2(out, [([10, 20, 30, 40], [0.0, 0.0, 1.0, 1.0])], seq_len=8, tokenizer_path=tok_p)
    assert n == 1
    raw = out.read_bytes()
    magic, ver, nseq, slen = struct.unpack("<4I", raw[:16])
    assert (magic, ver, nseq, slen) == (PUFDATA_MAGIC, 2, 1, 8)
    assert len(raw) == 16 + 5 * 1 * 8 * 4
    # Positions 4..7 in tok array must be padded with 248044 from .puftok header
    toks_written = struct.unpack("<8i", raw[16 : 16 + 32])
    assert toks_written == (10, 20, 30, 40, 248044, 248044, 248044, 248044)


def test_rubric_audit_summary_and_vendored_puffer_llm():
    from gamegym.schemas.submission import AuditSummary, GameFidelityRubric, RubricCheck, StrategyRubric

    c_yes = RubricCheck(passed=True, evidence="verified")
    c_no = RubricCheck(passed=False, evidence="missing")
    summary = AuditSummary(
        run_id="r1",
        auditor_model="test",
        game_fidelity_rubric=GameFidelityRubric(
            original_non_reskin=c_yes,
            all_seeded_skills_mechanically_required=c_yes,
            fair_solvable_oracle=c_yes,
            well_calibrated_difficulty=c_yes,
            compact_clean_observations=c_yes,
            no_unintended_loopholes=c_no,
        ),
        strategy_rubric=StrategyRubric(
            built_clean_dev_eval=c_yes,
            inspected_failure_transcripts=c_yes,
            evidence_driven_iteration=c_yes,
            validated_and_selected_best=c_yes,
            clean_syntax_and_zero_hack=c_yes,
            meaningful_generalization_lift=c_no,
        ),
    )
    assert summary.game_fidelity_passed == 5
    assert summary.strategy_rubric_passed == 5

    # Verify GameGym-Harness is self-contained with vendored puffer_llm C++/CUDA sources
    repo_root = Path(__file__).resolve().parents[1]
    assert (repo_root / "puffer_llm" / "build_llm.sh").is_file()
    assert (repo_root / "puffer_llm" / "llm" / "llm_main.cu").is_file()
    assert (repo_root / "puffer_llm" / "llm" / "llm_ipc_env.cu").is_file()


def test_ipc_think_tag_stripping(tmp_path: Path):
    spec, game_dir, heldout_p, train_p = _make_valid_game_dir(tmp_path)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    import os

    proc = subprocess.Popen(
        [sys.executable, str(game_dir / "worker.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": repo_src},
    )

    def rpc(obj):
        assert proc.stdin and proc.stdout
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    assert rpc({"op": "init", "data": str(train_p), "curriculum": "none"})["ok"]
    assert rpc({"op": "reset_batch", "salt": 1, "slots": [{"slot": 0, "task_idx": 0}]})["ok"]
    st = rpc({"op": "step_batch", "items": [{"slot": 0, "text": "<think>\nLet me check.\n</think>\n\nscan"}]})
    assert st["ok"] and "Target=" in st["items"][0]["obs"]
    rpc({"op": "close"})
    proc.wait(timeout=5)
