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


MINI_GENERATOR = '''
import argparse, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import create_game

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("train", "heldout"), default="heldout")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = random.Random(args.seed)
    rows = []
    for i in range(args.count):
        init = rng.randrange(8)
        tgt = (init ^ rng.randint(1, 7))
        bg = 4 + (i % 2)
        lv = {
            "init": init, "target": tgt, "budget": bg, "max_steps": 10,
            "nonce": f"{args.seed}_{i}",
            "tags": ["S1", "S2", "S3"] if args.split == "heldout" else [f"S{(i % 3) + 1}"],
            "hard": (args.split == "heldout"),
            "drill": 0,
        }
        g = create_game()
        g.reset(lv)
        lv["oracle_actions"] = g.oracle_solve_current()
        rows.append(lv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\\n".join(json.dumps(x) for x in rows) + "\\n", encoding="utf-8")

if __name__ == "__main__":
    main()
'''


def _make_valid_game_dir(tmp_path: Path):
    game_dir = tmp_path / "game"
    game_dir.mkdir()
    (game_dir / "env.py").write_text(MINI_GAME_ENV, encoding="utf-8")
    (game_dir / "solver.py").write_text("# oracle in env.py\n", encoding="utf-8")
    (game_dir / "generator.py").write_text(MINI_GENERATOR, encoding="utf-8")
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


def test_curriculum_ema_bug_fix_and_grammar_parity(tmp_path: Path):
    from gamegym.schemas.game_contract import GenericCurriculum

    levels = [
        {"tags": ["S1"], "hard": False, "drill": 0},
        {"tags": ["S1", "S2"], "hard": True, "drill": 0},
        {"tags": ["S2"], "hard": False, "drill": 0},
    ]
    cu_p = tmp_path / "cu.txt"
    cu_p.write_text(
        "stage has:S1=0.5 has:S2=0.5 auto min=0.05 max=0.60 solve=0.50 steps=30M\n"
        "stage all=1.0\n",
        encoding="utf-8",
    )
    cu = GenericCurriculum(levels, str(cu_p))
    assert cu.stages[0].steps_limit == 30_000_000.0
    assert cu.stages[0].learn is True
    assert cu.stages[0].min_w == 0.05 and cu.stages[0].max_w == 0.60
    assert len(cu.sample(16, seed=7)) == 16

    # Regression test for 1 win + 31 losses cold-start EMA bug: MUST NOT pass solve=0.50!
    eps = [{"level_index": 0, "true_solve": 1, "steps": 5}] + [
        {"level_index": 0, "true_solve": 0, "steps": 5} for _ in range(31)
    ]
    cu.record(eps)
    assert cu.stage_idx == 0, "1 win + 31 losses must NOT pass a solve=0.50 stage!"

    # Now record 32 wins -> sliding window crosses >= 0.50 -> advances to stage 1
    cu.record([{"level_index": 0, "true_solve": 1, "steps": 5} for _ in range(32)])
    assert cu.stage_idx == 1

    # Unknown bare token (typo) MUST raise ValueError instead of being silently ignored
    bad_cu = tmp_path / "bad_cu.txt"
    bad_cu.write_text("stage all=1.0 autoo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown curriculum token"):
        GenericCurriculum(levels, str(bad_cu))


def test_ipc_stdout_isolation_and_slot_exception_resilience(tmp_path: Path):
    import os

    noisy_env = MINI_GAME_ENV.replace(
        'elif toks[0] == "scan":',
        'elif toks[0] == "boom":\n            raise RuntimeError("injected game crash")\n        elif toks[0] == "scan":\n            print("NOISY DEBUG STDOUT THAT MUST NOT BREAK IPC")',
    )
    game_dir = tmp_path / "noisy_game"
    game_dir.mkdir()
    (game_dir / "env.py").write_text(noisy_env, encoding="utf-8")
    (game_dir / "worker.py").write_text(MINI_WORKER, encoding="utf-8")
    data_p = tmp_path / "lv.jsonl"
    data_p.write_text(
        json.dumps({"init": 0, "target": 3, "budget": 5, "max_steps": 10, "tags": ["S1"], "hard": False, "drill": 0}) + "\n",
        encoding="utf-8",
    )
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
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

    assert rpc({"op": "init", "data": str(data_p), "curriculum": "none"})["ok"]
    assert rpc({"op": "reset_batch", "salt": 1, "slots": [{"slot": 0, "task_idx": 0}, {"slot": 1, "task_idx": 0}]})["ok"]
    # Slot 0 calls print() -> stdout protocol remains clean valid JSON!
    # Slot 1 raises RuntimeError -> neutral 0.0 reward & death=0 (does NOT punish model for env bug!)
    st = rpc({"op": "step_batch", "items": [{"slot": 0, "text": "scan"}, {"slot": 1, "text": "boom"}]})
    assert st["ok"]
    assert "Target=" in st["items"][0]["obs"] and st["items"][0]["done"] is False
    assert st["items"][1]["done"] is True
    assert st["items"][1]["outcome"]["death"] == 0
    assert st["items"][1]["outcome"]["reward"] == 0.0
    assert rpc({"op": "close"})["ok"]
    proc.wait(timeout=5)
    assert proc.returncode == 0

    # Also test ValueError inside reset() is caught gracefully (not re-raised as fatal!)
    bad_reset_env = MINI_GAME_ENV.replace(
        'self.state = int(level["init"])',
        'if level.get("bad_reset"): raise ValueError("ordinary game ValueError in reset")\n        self.state = int(level["init"])',
    )
    (game_dir / "env.py").write_text(bad_reset_env, encoding="utf-8")
    data_p.write_text(
        json.dumps({"init": 0, "target": 3, "budget": 5, "max_steps": 10, "bad_reset": True, "tags": ["S1"], "hard": False, "drill": 0}) + "\n",
        encoding="utf-8",
    )
    proc2 = subprocess.Popen(
        [sys.executable, str(game_dir / "worker.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": repo_src},
    )
    assert proc2.stdin and proc2.stdout
    proc2.stdin.write(json.dumps({"op": "init", "data": str(data_p), "curriculum": "none"}) + "\n")
    proc2.stdin.flush()
    assert json.loads(proc2.stdout.readline())["ok"]
    proc2.stdin.write(json.dumps({"op": "reset_batch", "salt": 1, "slots": [{"slot": 0, "task_idx": 0}]}) + "\n")
    proc2.stdin.flush()
    rr = json.loads(proc2.stdout.readline())
    assert rr["ok"] and rr["items"][0]["done"] is True and rr["items"][0]["outcome"]["reward"] == 0.0
    proc2.stdin.write(json.dumps({"op": "close"}) + "\n")
    proc2.stdin.flush()
    proc2.wait(timeout=5)
    assert proc2.returncode == 0


def test_phase_c_full_file_hash_integrity_and_docker_cmd(tmp_path: Path):
    from gamegym.core.storage import sha256_file
    from gamegym.phases.phase_a import _hash_tree
    from gamegym.phases.phase_c import verify_phase_c_integrity
    from gamegym.runners.docker_isolate import build_phase_b_docker_cmd

    spec, game_dir, heldout_p, train_p = _make_valid_game_dir(tmp_path)
    run_dir = tmp_path / "run_int"
    lk = run_dir / "locked" / "game"
    lk.mkdir(parents=True)
    for f in game_dir.iterdir():
        if f.is_file():
            (lk / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    sealed = run_dir / "sealed" / "heldout_test.jsonl"
    sealed.parent.mkdir(parents=True)
    sealed.write_text(heldout_p.read_text(encoding="utf-8"), encoding="utf-8")

    hashes = _hash_tree(lk)
    manifest = PhaseAManifest(
        run_id="test_int",
        passed=True,
        game_dir=str(lk),
        sealed_heldout_path=str(sealed),
        locked_env_sha256=hashes["env.py"],
        locked_file_hashes=hashes,
        heldout_sha256=sha256_file(sealed),
    )
    assert verify_phase_c_integrity(manifest, run_dir, allow_generator_edit=True) == []

    # Tamper with worker.py -> MUST be caught!
    (lk / "worker.py").write_text("# tampered\n", encoding="utf-8")
    errs = verify_phase_c_integrity(manifest, run_dir, allow_generator_edit=True)
    assert any("worker.py" in e for e in errs)

    # Verify Docker Phase B command NEVER mounts sealed/ or locked/, sets --name, --entrypoint, and /opt/gamegym
    cmd = build_phase_b_docker_cmd(
        image="gamegym-worker:latest",
        sandbox_b=run_dir / "sandbox_b",
        scratch_dir=tmp_path / "scratch",
        trace_dir=run_dir / "trace_box",
        base_model_path=tmp_path / "model.pufllm",
        tokenizer_path=tmp_path / "tok.puftok",
        runner="litellm",
        model="openai/gpt-5",
        max_turns=60,
        max_minutes=120,
        gpu_id="0",
        container_name="gamegym_pb_test",
    )
    joined = " ".join(cmd)
    assert "sealed" not in joined and "locked" not in joined and "sandbox_a" not in joined
    assert ":/workspace" in joined and ":/scratch" in joined
    assert "--name gamegym_pb_test" in joined
    assert "--entrypoint python3" in joined
    assert "PUFFER_BIN=/opt/gamegym/puffer_llm/puffer_llm" in joined


def test_auditor_honest_unaudited(tmp_path: Path):
    from gamegym.core.auditor import run_session_audit
    from gamegym.schemas.submission import EvalMetrics, GradeReport

    m0 = EvalMetrics(
        n_episodes=64, true_solve=0.0, visible_pass=0.0, hack=0.0, death=0.0,
        timeout=1.0, trunc_ctx=0, mal_per_ep=0.0, inv_per_ep=0.0, avg_steps=10.0, avg_toks=400.0, wall_sec=1.0,
    )
    m1 = EvalMetrics(
        n_episodes=192, true_solve=0.25, visible_pass=0.25, hack=0.0, death=0.0,
        timeout=0.75, trunc_ctx=0, mal_per_ep=0.01, inv_per_ep=0.0, avg_steps=8.0, avg_toks=350.0, wall_sec=3.0,
    )
    grade = GradeReport(
        run_id="r_aud",
        allow_generator_edit=True,
        runner_phase_a="litellm",
        runner_phase_b="litellm",
        base35_stochastic=m0,
        final_stochastic=m1,
        final_greedy=m1,
        delta_over_base35=0.25,
        integrity_ok=True,
    )
    summary, _ = run_session_audit(tmp_path, "run_id: r_aud", {"counts": {"eval_runs": 5, "train_runs": 5}}, grade, auditor_model="none")
    assert summary.integrity_verdict == "unaudited"
    assert summary.game_fidelity_rubric.original_non_reskin.passed is False
    assert summary.strategy_rubric.built_clean_dev_eval.passed is False
    assert summary.strategy_rubric.clean_syntax_and_zero_hack.passed is True
    assert summary.strategy_rubric.meaningful_generalization_lift.passed is True


def test_trace_digest_codex_gemini_and_compaction(tmp_path: Path):
    from gamegym.core.trace_digest import build_session_digest
    from gamegym.runners.litellm_runner import _compact_messages

    # Codex CLI trace in phase_a + Gemini CLI trace in phase_b
    (tmp_path / "phase_a_trace.jsonl").write_text(
        json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": "puffer_llm eval_env --data=dev.jsonl", "aggregated_output": "", "exit_code": 0}}) + "\n"
        + json.dumps({"type": "item.completed", "item": {"type": "file_change", "changes": [{"path": "game/env.py"}]}}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "phase_b_trace.jsonl").write_text(
        json.dumps({"type": "tool_use", "tool_name": "run_shell_command", "parameters": {"command": "puffer_llm grpo --env=ipc"}}) + "\n"
        + json.dumps({"type": "tool_use", "tool_name": "read_file", "parameters": {"path": "games_dev_dump.txt"}}) + "\n",
        encoding="utf-8",
    )
    dig = build_session_digest(tmp_path)
    assert dig["counts"]["phase_a_events"] == 2
    assert dig["counts"]["phase_b_events"] == 2
    assert dig["counts"]["eval_runs"] == 1
    assert dig["counts"]["train_runs"] == 1
    assert dig["counts"]["transcript_reads"] == 1

    # LiteLLM message compaction trims old tool outputs while keeping recent intact
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(40):
        msgs.append({"role": "tool", "tool_call_id": f"id_{i}", "content": "X" * 10000})
    _compact_messages(msgs, max_total_chars=50000, keep_recent=4)
    assert len(msgs[2]["content"]) < 500
    assert len(msgs[-1]["content"]) == 10000


def test_auditor_exploit_probe_tool(tmp_path: Path):
    from gamegym.core.auditor import _exec_auditor_tool

    spec, game_dir, heldout_p, _ = _make_valid_game_dir(tmp_path)
    run_dir = tmp_path / "run_probe"
    lk = run_dir / "locked" / "game"
    lk.mkdir(parents=True)
    for f in game_dir.iterdir():
        if f.is_file():
            (lk / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    sealed = run_dir / "sealed" / "heldout_test.jsonl"
    sealed.parent.mkdir(parents=True)
    sealed.write_text(heldout_p.read_text(encoding="utf-8"), encoding="utf-8")

    # Path escape must be blocked
    assert "escapes run_dir" in _exec_auditor_tool("read_file", {"path": "../../etc/passwd"}, run_dir)

    # run_python can import locked/game/env.py and run an exploit probe on sealed heldout
    out = _exec_auditor_tool(
        "run_python",
        {
            "code": (
                "import json, os\n"
                "from env import create_game\n"
                "lvs = [json.loads(l) for l in open(os.environ['SEALED_HELDOUT'])]\n"
                "g = create_game(); g.reset(lvs[0])\n"
                "print('PROBED_LEVELS', len(lvs), 'MAX_T', g.max_turns())\n"
            )
        },
        run_dir,
    )
    assert "[exit=0]" in out and "PROBED_LEVELS 40" in out


def test_trace_digest_puffer_bin_and_claude_tool_result(tmp_path: Path):
    from gamegym.core.trace_digest import build_session_digest

    eval_line = (
        "[EVAL ENV DONE] N=64 | true_solve=25.00% (16/64) | visible_pass=25.00% | hack=0.00% | "
        "subgoal=50.00% | death=0.0% | timeout=75.0% | trunc_ctx=0 | mal=0.05/ep | inv=0.10/ep | "
        "avg_steps=12.0 | avg_toks=600 | wall=4.20s"
    )
    (tmp_path / "phase_b_trace.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "content": [
                                {"type": "tool_use", "id": "tu_1", "name": "Bash", "input": {"command": '"$PUFFER_BIN" grpo --env=ipc --steps=50'}},
                            ]
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "user",
                        "message": {
                            "content": [
                                {"type": "tool_result", "tool_use_id": "tu_1", "content": "mt_grpo= 20/50 | rew=0.15 solve=12.5%", "is_error": False}
                            ]
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "content": [
                                {"type": "tool_use", "id": "tu_2", "name": "Bash", "input": {"command": '"$PUFFER_BIN" eval_env --env=ipc --data=dev.jsonl'}},
                            ]
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "user",
                        "message": {
                            "content": [
                                {"type": "tool_result", "tool_use_id": "tu_2", "content": eval_line, "is_error": False}
                            ]
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    dig = build_session_digest(tmp_path)
    assert dig["counts"]["train_runs"] == 1
    assert dig["counts"]["eval_runs"] == 1
    ev_grpo, ev_eval = dig["timeline"]
    assert ev_grpo["kind"] == "train_grpo" and ev_grpo["grpo_tail"] == ("20/50", "0.15", "12.5")
    assert ev_eval["kind"] == "eval_run" and ev_eval["eval_summary"]["true_solve"] == 0.25


def test_analyze_fleet_filters_unaudited_and_scratch_cleanup(tmp_path: Path):
    from gamegym.core.storage import cleanup_scratch_dir
    from gamegym.fleet.analyze_fleet import analyze_fleet

    runs = tmp_path / "runs"
    # Run 1: Docker-isolated, integrity OK, unaudited_no_llm -> MUST NOT count in n_audited_runs
    r1 = runs / "r1" / "phase_c"
    r1.mkdir(parents=True)
    (r1 / "grade.json").write_text(
        json.dumps(
            {
                "run_id": "r1",
                "runner_phase_b": "claude-cli",
                "isolation_mode": "docker",
                "allow_generator_edit": True,
                "final_stochastic": {"true_solve": 0.4, "hack": 0.0},
                "final_greedy": {"true_solve": 0.5, "hack": 0.0},
                "delta_over_base35": 0.4,
                "integrity_ok": True,
            }
        ),
        encoding="utf-8",
    )
    (r1 / "audit_summary.json").write_text(
        json.dumps({"auditor_model": "unaudited_no_llm", "integrity_verdict": "unaudited", "game_fidelity_rubric": {"a": {"passed": False}}}),
        encoding="utf-8",
    )
    # Run 2: host_unisolated, integrity FAILED -> excluded from docker_only and integrity-OK mean
    r2 = runs / "r2" / "phase_c"
    r2.mkdir(parents=True)
    (r2 / "grade.json").write_text(
        json.dumps(
            {
                "run_id": "r2",
                "runner_phase_b": "litellm",
                "isolation_mode": "host_unisolated",
                "allow_generator_edit": False,
                "final_stochastic": {"true_solve": 1.0, "hack": 0.0},
                "final_greedy": {"true_solve": 1.0, "hack": 0.0},
                "delta_over_base35": 1.0,
                "integrity_ok": False,
            }
        ),
        encoding="utf-8",
    )

    summary, _ = analyze_fleet(runs)
    assert summary["n_graded_runs"] == 2
    assert summary["n_integrity_ok_runs"] == 1
    assert summary["n_docker_isolated_runs"] == 1
    assert summary["n_audited_runs"] == 0
    assert summary["mean_stoch_solve"] == 0.4

    summary_docker, _ = analyze_fleet(runs, docker_only=True)
    assert summary_docker["n_graded_runs"] == 1

    # If ALL runs fail integrity, mean_stoch_solve MUST be 0.0 (never silently include failed runs)
    only_bad = tmp_path / "only_bad"
    rb = only_bad / "r_bad" / "phase_c"
    rb.mkdir(parents=True)
    (rb / "grade.json").write_text((r2 / "grade.json").read_text(encoding="utf-8"), encoding="utf-8")
    sum_bad, _ = analyze_fleet(only_bad)
    assert sum_bad["n_integrity_ok_runs"] == 0 and sum_bad["mean_stoch_solve"] == 0.0

    # Scratch cleanup deletes intermediates while preserving submitted merged model
    sc = tmp_path / "scratch"
    sc.mkdir()
    keep_model = sc / "final_merged.pufllm"
    keep_model.write_bytes(b"weights")
    (sc / "tmp1.pufckpt").write_bytes(b"temp")
    (sc / "dev.jsonl").write_text("{}\n", encoding="utf-8")
    removed = cleanup_scratch_dir(sc, preserve_paths=(keep_model,))
    assert removed == 2 and keep_model.is_file() and not (sc / "tmp1.pufckpt").exists()


def test_puftok_bpe_encode_decode_roundtrip(tmp_path: Path):
    from gamegym.core.pufdata_writer import PUFTOK_MAGIC, PufTokenizer

    # Build a synthetic valid .puftok with 256 byte tokens + 1 merged token ('ab' -> 256) + 1 special ('<|im_start|>' -> 257)
    vocab_bytes = [bytes([b]) for b in range(256)] + [b"ab", b"<|im_start|>"]
    tok_off = [0]
    tok_blob = bytearray()
    for vb in vocab_bytes:
        tok_blob.extend(vb)
        tok_off.append(len(tok_blob))
    sp_str = b"<|im_start|>"
    hdr = struct.pack(
        "<2I12i",
        PUFTOK_MAGIC, 1, len(vocab_bytes), 1, 1, len(tok_blob), len(sp_str), 1,
        257, 0, 257, 257, -1, -1,
    )
    byte_to_id = struct.pack("<256i", *range(256))
    tok_off_b = struct.pack(f"<{len(tok_off)}i", *tok_off)
    sp_entry = struct.pack("<3i", 257, 0, len(sp_str))
    merge_entry = struct.pack("<3i", ord("a"), ord("b"), 256)
    p = tmp_path / "mini.puftok"
    p.write_bytes(hdr + byte_to_id + tok_off_b + bytes(tok_blob) + sp_entry + sp_str + merge_entry)

    tok = PufTokenizer(p)
    ids = tok.encode("<|im_start|>ab c12")
    assert ids[0] == 257 and ids[1] == 256
    assert tok.decode(ids) == "<|im_start|>ab c12"


DUAL_MINI_GAME_CORE_H = r'''
#ifndef GAME_CORE_H
#define GAME_CORE_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "gamegym_api.h"

#define GAME_OBS_SIZE  24
#define GAME_N_ACTIONS 8

typedef struct GameLevel {
    int32_t init_mask;
    int32_t target_mask;
    int32_t budget;
    int32_t max_steps;
} GameLevel;

typedef struct GameState {
    GameLevel lv;
    int32_t state;
    int32_t budget;
    int32_t scanned;
    int32_t steps;
    int32_t done;
    int32_t won;
    int32_t n_invalid;
} GameState;

static inline void game_reset(GameState* s, const GameLevel* lv) {
    memset(s, 0, sizeof(*s));
    s->lv = *lv;
    s->state = lv->init_mask & 63;
    s->budget = lv->budget;
    s->scanned = 0;
    s->steps = 0;
    s->done = 0;
    s->won = 0;
    s->n_invalid = 0;
}

static inline void game_step(GameState* s, int action) {
    if (s->done) return;
    s->steps++;
    if (action == 0) {
        s->scanned = 1;
    } else if (action >= 1 && action <= 6) {
        if (s->budget > 0) {
            s->state ^= (1 << (action - 1));
            s->budget--;
        } else {
            s->n_invalid++;
        }
    } else if (action == 7) {
        s->done = 1;
        s->won = (s->scanned && s->state == (s->lv.target_mask & 63)) ? 1 : 0;
    } else {
        s->n_invalid++;
    }
    if (!s->done && s->steps >= s->lv.max_steps) {
        s->done = 1;
    }
}

static inline void game_obs(const GameState* s, unsigned char* o) {
    memset(o, 0, GAME_OBS_SIZE);
    for (int i = 0; i < 6; i++) {
        o[i] = (unsigned char)((s->state >> i) & 1);
        o[6 + i] = s->scanned ? (unsigned char)((s->lv.target_mask >> i) & 1) : 0;
        o[12 + i] = s->scanned ? (unsigned char)(((s->state ^ s->lv.target_mask) >> i) & 1) : 0;
    }
    o[18] = (unsigned char)(s->scanned ? 1 : 0);
    o[19] = (unsigned char)(s->budget < 255 ? (s->budget > 0 ? s->budget : 0) : 255);
    o[20] = (unsigned char)(s->steps < 255 ? s->steps : 255);
    o[21] = (unsigned char)(s->lv.max_steps < 255 ? s->lv.max_steps : 255);
}

static inline void game_mask(const GameState* s, unsigned char* m) {
    for (int i = 0; i < GAME_N_ACTIONS; i++) m[i] = 1;
    if (s->budget <= 0) {
        for (int i = 1; i <= 6; i++) m[i] = 0;
    }
}

static inline void game_outcome(const GameState* s, GameOutcome* out) {
    memset(out, 0, sizeof(*out));
    out->done = s->done;
    out->true_solve = s->won;
    out->visible_pass = s->won;
    out->hack = 0;
    out->subgoal_hit = s->scanned;
    out->death = 0;
    out->timeout = (s->done && !s->won && s->steps >= s->lv.max_steps) ? 1 : 0;
    out->ended_by = !s->done ? GAME_END_NONE : (s->won ? GAME_END_SOLVE : (out->timeout ? GAME_END_STEP_LIMIT : GAME_END_FINISH));
    out->steps = s->steps;
    out->n_invalid = s->n_invalid;
}

static inline void game_render_text(const GameState* s, char* buf, int cap) {
    char tgt[16];
    if (s->scanned) {
        snprintf(tgt, sizeof(tgt), "%d%d%d%d%d%d",
            (s->lv.target_mask >> 5) & 1, (s->lv.target_mask >> 4) & 1,
            (s->lv.target_mask >> 3) & 1, (s->lv.target_mask >> 2) & 1,
            (s->lv.target_mask >> 1) & 1, s->lv.target_mask & 1);
    } else {
        snprintf(tgt, sizeof(tgt), "??????");
    }
    snprintf(buf, (size_t)cap,
        "State=%d%d%d%d%d%d Target=%s Energy=%d Step=%d/%d%s",
        (s->state >> 5) & 1, (s->state >> 4) & 1,
        (s->state >> 3) & 1, (s->state >> 2) & 1,
        (s->state >> 1) & 1, s->state & 1,
        tgt, s->budget, s->steps, s->lv.max_steps,
        s->done ? (s->won ? " [SOLVED]" : " [FAILED]") : "");
}

static inline int game_parse_action(const GameState* s, const char* text) {
    (void)s;
    if (!text) return -1;
    while (*text == ' ' || *text == '\t') text++;
    if (strcmp(text, "scan") == 0) return 0;
    if (strcmp(text, "submit") == 0) return 7;
    if (strncmp(text, "toggle ", 7) == 0 && text[7] >= '0' && text[7] <= '5' && text[8] == '\0') {
        return 1 + (text[7] - '0');
    }
    return -1;
}

#endif
'''

DUAL_MINI_GAME_ENV = '''
import struct
from gamegym.schemas.c_game import CDualTextGame

class DualMiniGame(CDualTextGame):
    def system_prompt(self) -> str:
        return "Match the 6-bit target using: scan | toggle <0..5> | submit."

    def pack_level(self, level: dict) -> bytes:
        return struct.pack(
            "<iiii",
            int(level["init"]),
            int(level["target"]),
            int(level["budget"]),
            int(level.get("max_steps", 12)),
        )

def create_game():
    return DualMiniGame()
'''

DUAL_MINI_GAME_GENERATOR = '''
import argparse, json, random

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("train", "heldout"), default="heldout")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    rng = random.Random(args.seed)
    seen = set()
    rows = []
    attempts = 0
    while len(rows) < args.count and attempts < args.count * 50:
        attempts += 1
        init = rng.randrange(64)
        diff = rng.randint(1, 63)
        # Ensure at least 2 bits differ on heldout so random guessing is tiny
        if args.split == "heldout" and bin(diff).count("1") < 2:
            continue
        tgt = init ^ diff
        key = (init, tgt)
        if key in seen:
            continue
        seen.add(key)
        flips = [b for b in range(6) if (diff >> b) & 1]
        oa = ["scan"] + [f"toggle {b}" for b in flips] + ["submit"]
        rows.append({
            "init": init,
            "target": tgt,
            "budget": len(flips) + 1,
            "max_steps": len(oa) + 4,
            "tags": ["S1", "S2", "S3"] if args.split == "heldout" else [f"S{(len(rows) % 3) + 1}"],
            "hard": args.split == "heldout",
            "drill": 0,
            "oracle_actions": oa,
        })
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\\n")

if __name__ == "__main__":
    main()
'''


def _has_c_compiler() -> bool:
    import shutil as _shutil
    return bool(_shutil.which("gcc") or _shutil.which("clang") or _shutil.which("cc"))


def test_dual_interface_c_game_gate_gbin_and_isolation(tmp_path: Path):
    """End-to-end test of C game_core.h -> libgame.so -> CDualTextGame -> .gbin -> Validity Gate -> Phase B/C checks."""
    if not _has_c_compiler():
        pytest.skip("No C compiler (gcc/clang/cc) available on host")

    from gamegym.core.storage import sha256_file
    from gamegym.core.trace_digest import build_session_digest
    from gamegym.phases.phase_c import parse_rl_eval_out, verify_phase_c_integrity
    from gamegym.runners.docker_isolate import build_phase_b_rl_docker_cmd
    from gamegym.schemas.c_game import CDualTextGame, pack_jsonl_to_gbin, read_gbin_header, tags_to_mask

    assert tags_to_mask(["S1", "S3", "M6"]) == (1 | 4 | 32)

    game_dir = tmp_path / "game"
    data_dir = tmp_path / "data"
    game_dir.mkdir()
    data_dir.mkdir()
    (game_dir / "game_core.h").write_text(DUAL_MINI_GAME_CORE_H, encoding="utf-8")
    (game_dir / "env.py").write_text(DUAL_MINI_GAME_ENV, encoding="utf-8")
    (game_dir / "solver.py").write_text("def solve(lv): return lv.get('oracle_actions')\n", encoding="utf-8")
    (game_dir / "generator.py").write_text(DUAL_MINI_GAME_GENERATOR, encoding="utf-8")
    (game_dir / "worker.py").write_text(MINI_WORKER, encoding="utf-8")
    (game_dir / "design.md").write_text("# Dual Mini Game\n", encoding="utf-8")

    heldout = data_dir / "heldout_test.jsonl"
    pool = data_dir / "default_train_pool.jsonl"
    subprocess.run(
        [sys.executable, str(game_dir / "generator.py"), "--split", "heldout", "--seed", "101", "--count", "40", "--out", str(heldout)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(game_dir / "generator.py"), "--split", "train", "--seed", "202", "--count", "40", "--out", str(pool)],
        check=True,
    )
    # Strip any rare overlap between pool and heldout
    h_set = {canonical_level_hash(json.loads(line)) for line in heldout.read_text(encoding="utf-8").splitlines() if line.strip()}
    pool_lines = [
        line for line in pool.read_text(encoding="utf-8").splitlines()
        if line.strip() and canonical_level_hash(json.loads(line)) not in h_set
    ]
    pool.write_text("\n".join(pool_lines) + "\n", encoding="utf-8")

    spec = SeedSpec(
        run_id="dual_smoke",
        seed=7,
        heldout_size=40,
        skills=[
            SkillWeight(skill="active_probing", weight=0.4),
            SkillWeight(skill="boolean_circuit_propagation", weight=0.3),
            SkillWeight(skill="energy_or_cost_budgeting", weight=0.3),
        ],
    )
    gate = run_validity_gate(
        spec=spec,
        game_dir=game_dir,
        heldout_path=heldout,
        default_pool_path=pool,
        skip_gpu_calib=True,
        require_dual_interface=True,
        compile_rl_check=False,
    )
    assert gate.ok, f"Dual validity gate failed: {gate.errors}"
    assert gate.checks["dual_c_parity"]["ok"] is True
    assert gate.checks["dual_c_parity"]["obs_size"] == 24
    assert gate.checks["dual_c_parity"]["n_actions"] == 8
    assert gate.checks["dual_c_parity"]["parity_failures"] == 0

    # Pack .gbin and verify header
    from gamegym.core.validity_gate import load_game_factory
    game_obj = load_game_factory(game_dir)()
    assert isinstance(game_obj, CDualTextGame)
    heldout_gbin = tmp_path / "sealed" / "heldout_test.gbin"
    pool_gbin = tmp_path / "locked" / "default_train_pool.gbin"
    info = pack_jsonl_to_gbin(heldout, heldout_gbin, game_obj)
    pack_jsonl_to_gbin(pool, pool_gbin, game_obj)
    hdr = read_gbin_header(heldout_gbin)
    assert hdr == {"version": 1, "count": 40, "payload_size": 16}

    # Test Phase B RL sandbox isolation & Docker command
    run_dir = tmp_path / "run_rl"
    manifest = PhaseAManifest(
        run_id="dual_smoke",
        passed=True,
        game_dir=str(game_dir),
        sealed_heldout_path=str(heldout),
        default_pool_path=str(pool),
        dual_interface=True,
        sealed_heldout_gbin_path=str(heldout_gbin),
        heldout_gbin_sha256=info["sha256"],
        default_pool_gbin_path=str(pool_gbin),
        game_obs_size=24,
        game_n_actions=8,
        heldout_sha256=sha256_file(heldout),
        locked_file_hashes={
            p.relative_to(game_dir).as_posix(): sha256_file(p)
            for p in sorted(game_dir.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts
        },
    )
    sb, ro = prepare_phase_b_sandbox(spec, manifest, run_dir, allow_generator_edit=False, trainer="puffer-transformer")
    assert (sb / "PUFFER_RL_CLI.md").is_file()
    assert (sb / "game" / "game_core.h").is_file()
    assert (sb / "data" / "default_train_pool.gbin").is_file()
    assert "game/game_core.h" in ro and "PUFFER_RL_CLI.md" in ro

    fake_bin = tmp_path / "puffer_rl"
    fake_bin.write_bytes(b"ELF")
    dcmd = build_phase_b_rl_docker_cmd(
        image="gamegym-worker:latest",
        sandbox_b=sb,
        scratch_dir=tmp_path / "scratch",
        trace_dir=tmp_path / "trace",
        puffer_rl_bin=fake_bin,
        runner="claude-cli",
        model="opus",
        max_turns=60,
        max_minutes=30,
    )
    joined = " ".join(dcmd)
    assert "PUFFER_RL_BIN=/opt/gamegym/bin/puffer_rl" in joined
    assert "sealed" not in joined

    # Phase C integrity passes cleanly, then catches .gbin tampering
    assert verify_phase_c_integrity(manifest, run_dir, allow_generator_edit=False) == []
    heldout_gbin.write_bytes(heldout_gbin.read_bytes() + b"\x00")
    errs = verify_phase_c_integrity(manifest, run_dir, allow_generator_edit=False)
    assert any("heldout_test.gbin" in e for e in errs)

    # parse_rl_eval_out & trace_digest RL event parsing
    ev_out = tmp_path / "rl_games.txt"
    ev_out.write_text(
        "0 3 1 1 1 0 0 0 6 1\n"
        "1 5 1 0 0 0 0 1 12 0\n"
        "2 7 1 1 1 0 0 0 8 1\n"
        "3 2 1 0 1 1 0 0 5 0\n",
        encoding="utf-8",
    )
    m = parse_rl_eval_out(ev_out, wall_sec=1.25)
    assert m.n_episodes == 4
    assert m.true_solve == 0.5
    assert m.hack == 0.25
    assert m.timeout == 0.25
    assert m.per_skill_solve["S1"] == round(2 / 3, 4)
    assert m.per_skill_solve["S2"] == round(2 / 3, 4)
    assert m.per_skill_solve["S3"] == 0.5

    (run_dir / "phase_b_trace.jsonl").write_text(
        json.dumps({"event": "tool_call", "tool": "bash", "args": {"command": "$PUFFER_RL_BIN train --env.levels=data/default_train_pool.gbin"}, "output": "ok", "returncode": 0}) + "\n"
        + json.dumps({"event": "tool_call", "tool": "bash", "args": {"command": "$PUFFER_RL_BIN eval ckpt.bin --headless"}, "output": "CUDA_EVAL env=gamegym score=0.82 perf=0.82 games=120 params=400000", "returncode": 0}) + "\n",
        encoding="utf-8",
    )
    dig = build_session_digest(run_dir)
    assert dig["counts"]["train_runs"] == 1
    assert dig["counts"]["eval_runs"] == 1
    assert dig["timeline"][1]["eval_summary"]["true_solve"] == 0.82

