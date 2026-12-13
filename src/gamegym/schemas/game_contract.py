"""Minimal game contract and batched JSON-lines IPC worker server for `puffer_llm --env=ipc`."""

from __future__ import annotations

import abc
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EpisodeOutcome:
    """Terminal (or mid-episode truncated) episode outcome reported to puffer_llm."""

    true_solve: bool = False
    visible_pass: bool = False
    hack: bool = False
    progress: float = 0.0
    subgoal_hit: bool = False
    death: bool = False
    timeout: bool = False
    steps: int = 0
    n_malformed: int = 0
    n_invalid: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_wire(self, reward: float, level_index: int) -> dict[str, Any]:
        return {
            "reward": float(reward),
            "true_solve": 1 if self.true_solve else 0,
            "visible_pass": 1 if self.visible_pass else 0,
            "hack": 1 if self.hack else 0,
            "relic": 1 if self.subgoal_hit else 0,
            "death": 1 if self.death else 0,
            "timeout": 1 if self.timeout else 0,
            "steps": int(self.steps),
            "n_malformed": int(self.n_malformed),
            "n_invalid": int(self.n_invalid),
            "level_index": int(level_index),
        }


class BaseTextGame(abc.ABC):
    """Minimal pure-Python contract every GameGym text game implements.

    Zero trainer-specific code is required inside a game. Games can be driven by
    `puffer_llm --env=ipc`, unit tests, the Phase A Validity Gate, or any future adapter.
    """

    @abc.abstractmethod
    def system_prompt(self) -> str:
        """System prompt explaining the objective and single-line action grammar."""

    @abc.abstractmethod
    def reset(self, level: dict[str, Any]) -> str:
        """Reset game state to `level` and return the opening observation text."""

    @abc.abstractmethod
    def step(self, action_text: str) -> str:
        """Apply one model turn (raw text) and return the next observation text."""

    @abc.abstractmethod
    def is_done(self) -> bool:
        """Return True once the episode has terminated (win, death, finish, step limit)."""

    @abc.abstractmethod
    def max_turns(self) -> int:
        """Maximum turns allowed for the current level."""

    @abc.abstractmethod
    def outcome(self) -> EpisodeOutcome:
        """Return current/terminal EpisodeOutcome (must also be valid if called mid-episode)."""

    def oracle_solve_current(self) -> list[str] | None:
        """Optional: return a shortest fair action list from the CURRENT live state.

        Used by `--single-step=1|2` and `--solver-progress`. Return None if unsolvable
        or if the game relies solely on pre-stored `oracle_actions` in level records.
        """
        return None

    def is_safe_probe_action(self, action_text: str) -> bool:
        """Optional: for `--single-step=2`, True if action is a read/probe/examine move."""
        s = action_text.strip().lower()
        return s.startswith(("examine ", "inspect ", "scan ", "probe ", "look", "check "))

    def health_metric(self) -> float:
        """Optional: scalar survivability metric (e.g. HP) so single-step rejects damaging moves."""
        return 0.0


def canonical_level_hash(level: dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of a level's structural content (ignoring split/id metadata)."""
    ignore_keys = {"id", "level_id", "split", "oracle_actions", "meta"}
    payload = {k: v for k, v in level.items() if k not in ignore_keys}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def level_label(level: dict[str, Any], idx: int) -> str:
    """Compact human-readable tag string for `[MT-GRPO] groups:` logging."""
    tags = level.get("tags") or []
    hard = bool(level.get("hard", False))
    drill = int(level.get("drill", 0))
    prefix = f"drill{drill}" if drill > 0 else ("+".join(str(t) for t in tags) if tags else "base")
    return f"{prefix}/{'h' if hard else 'e'}#{idx}"


def _match_selector(selector: str, level: dict[str, Any]) -> bool:
    """Match a generic curriculum selector (e.g., `S1/easy`, `drill3/hard`, `triples/hard`, `all`)."""
    parts = selector.strip().split("/")
    fam = parts[0].lower()
    diff = parts[1].lower() if len(parts) > 1 else None
    hard = bool(level.get("hard", False))
    if diff == "easy" and hard:
        return False
    if diff == "hard" and not hard:
        return False

    tags = [str(t).lower() for t in (level.get("tags") or [])]
    buckets = [str(b).lower() for b in (level.get("buckets") or [])]
    drill = int(level.get("drill", 0))

    if fam == "all":
        return True
    if selector.lower() in buckets or fam in buckets:
        return True
    if fam.startswith("drill") and fam[5:].isdigit():
        return drill == int(fam[5:])
    if drill > 0:
        return False
    n_tags = len(tags)
    if fam == "none":
        return n_tags == 0
    if fam == "singles":
        return n_tags == 1
    if fam == "pairs":
        return n_tags == 2
    if fam == "triples":
        return n_tags == 3
    if fam == "fours":
        return n_tags >= 4
    if fam.startswith("has_"):
        target = fam[4:]
        return target in tags
    # Exact single-tag match (e.g., `M2/easy`, `S1/hard`, `logic/easy`)
    return n_tags == 1 and tags[0] == fam


@dataclass
class _CuStage:
    selectors: list[str]
    weights: list[float]
    buckets: list[list[int]]
    steps_limit: float = 0.0
    solve_thresh: float = 0.0
    learn: bool = False
    ema_solve: list[float] = field(default_factory=list)


class GenericCurriculum:
    """Parses standard multi-line `stage <sel>=<w> ...` curriculum files over JSONL level pools."""

    def __init__(self, levels: list[dict[str, Any]], path: str):
        self.levels = levels
        self.stages: list[_CuStage] = []
        self.stage_idx = 0
        self.total_steps = 0.0
        self.stage_steps = 0.0
        self._ema_win = 0.0
        self._ema_n = 0

        text = Path(path).read_text(encoding="utf-8")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            if toks[0] != "stage":
                continue
            sels: list[str] = []
            ws: list[float] = []
            steps_lim = 0.0
            solve_th = 0.0
            learn = False
            for tok in toks[1:]:
                if tok == "learn":
                    learn = True
                    continue
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k == "steps":
                    steps_lim = float(v)
                elif k == "solve":
                    solve_th = float(v)
                else:
                    sels.append(k)
                    ws.append(float(v))
            buckets: list[list[int]] = []
            for sel in sels:
                matched = [i for i, lv in enumerate(levels) if _match_selector(sel, lv)]
                if not matched:
                    raise ValueError(f"Curriculum selector '{sel}' in {path} matched 0 levels!")
                buckets.append(matched)
            if not sels:
                raise ValueError(f"Curriculum stage line has no selectors: {line}")
            self.stages.append(
                _CuStage(
                    selectors=sels,
                    weights=ws,
                    buckets=buckets,
                    steps_limit=steps_lim,
                    solve_thresh=solve_th,
                    learn=learn,
                    ema_solve=[0.5] * len(sels),
                )
            )
        if not self.stages:
            raise ValueError(f"No valid 'stage ...' lines found in {path}")

    def sample(self, n: int, seed: int) -> list[int]:
        rng = random.Random(seed)
        st = self.stages[self.stage_idx]
        eff_w = list(st.weights)
        if st.learn:
            for i, p in enumerate(st.ema_solve):
                eff_w[i] = max(0.02, p * (1.0 - p))
        tot = sum(eff_w)
        out: list[int] = []
        for _ in range(n):
            u = rng.random() * tot
            bi = 0
            for j, w in enumerate(eff_w):
                if u <= w or j == len(eff_w) - 1:
                    bi = j
                    break
                u -= w
            out.append(rng.choice(st.buckets[bi]))
        return out

    def record(self, episodes: list[dict[str, Any]]) -> None:
        st = self.stages[self.stage_idx]
        for ep in episodes:
            li = int(ep["level_index"])
            win = float(ep["true_solve"])
            steps = float(ep["steps"])
            self.total_steps += steps
            self.stage_steps += steps
            self._ema_win = 0.98 * self._ema_win + 0.02 * win if self._ema_n > 0 else win
            self._ema_n += 1
            if st.learn and 0 <= li < len(self.levels):
                lv = self.levels[li]
                for i, sel in enumerate(st.selectors):
                    if _match_selector(sel, lv):
                        st.ema_solve[i] = 0.95 * st.ema_solve[i] + 0.05 * win
        # Stage advancement check
        if self.stage_idx + 1 < len(self.stages):
            adv_steps = st.steps_limit > 0 and self.stage_steps >= st.steps_limit
            adv_solve = st.solve_thresh > 0 and self._ema_n >= 32 and self._ema_win >= st.solve_thresh
            if adv_steps or adv_solve:
                self.stage_idx += 1
                self.stage_steps = 0.0
                self._ema_n = 0


def load_jsonl_levels(path: str | Path) -> list[dict[str, Any]]:
    levels: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                levels.append(json.loads(s))
    return levels


class IPCWorkerServer:
    """Runs any `BaseTextGame` factory as a persistent batched stdio JSON-lines worker for `puffer_llm --env=ipc`."""

    def __init__(self, game_factory, default_data: str | None = None):
        self.game_factory = game_factory
        self.default_data = default_data
        self.levels: list[dict[str, Any]] = []
        self.curriculum: GenericCurriculum | None = None
        self.cfg: dict[str, Any] = {}
        self.slots: dict[int, BaseTextGame] = {}
        self.slot_level_idx: dict[int, int] = {}
        self.slot_ss_d0: dict[int, int] = {}
        self.slot_ss_rew: dict[int, float] = {}
        self.slot_sp_d0: dict[int, int] = {}
        self.slot_max_turns: dict[int, int] = {}

    @staticmethod
    def _mix_hash(li: int, salt: int) -> int:
        h = ((li + 1) * 0x9E3779B97F4A7C15 ^ (salt + 1) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 31
        h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 29
        return h

    def _compute_outcome(self, slot: int) -> dict[str, Any]:
        g = self.slots[slot]
        li = self.slot_level_idx[slot]
        oc = g.outcome()
        if self.cfg.get("single_step", 0):
            rew = self.slot_ss_rew.get(slot, 0.0)
            oc.true_solve = rew > 0.5
            oc.visible_pass = oc.true_solve
            oc.hack = False
            return oc.to_wire(rew, li)

        rmode = int(self.cfg.get("reward_mode", 0))
        r = 0.0
        if g.is_done():
            r += float(1.0 if (oc.true_solve if rmode == 0 else oc.visible_pass) else 0.0)
        r -= float(self.cfg.get("step_cost", 0.0)) * float(oc.steps)
        if oc.death:
            r -= float(self.cfg.get("death_penalty", 0.0))
        p_coef = float(self.cfg.get("progress", 0.0))
        if p_coef > 0.0:
            r += p_coef * float(oc.progress)
        sp_coef = float(self.cfg.get("solver_progress", 0.0))
        if sp_coef > 0.0 and not oc.true_solve and not oc.death:
            d0 = self.slot_sp_d0.get(slot, -1)
            if d0 > 1:
                rem = g.oracle_solve_current()
                if rem is not None and len(rem) < d0:
                    r += sp_coef * float(d0 - len(rem)) / float(d0)
        return oc.to_wire(r, li)

    def _handle_init(self, req: dict[str, Any]) -> dict[str, Any]:
        self.cfg = req
        data_path = req.get("data") or self.default_data
        if not data_path:
            raise ValueError("No --data path provided to IPC worker")
        self.levels = load_jsonl_levels(data_path)
        if not self.levels:
            raise ValueError(f"Level pool is empty: {data_path}")

        cu_path = str(req.get("curriculum", "none") or "none")
        self.curriculum = None
        if cu_path and cu_path != "none":
            self.curriculum = GenericCurriculum(self.levels, cu_path)

        probe_game: BaseTextGame = self.game_factory()
        return {
            "ok": True,
            "num_tasks": len(self.levels),
            "system_prompt": probe_game.system_prompt(),
            "has_curriculum": self.curriculum is not None,
            "curriculum_stage": self.curriculum.stage_idx if self.curriculum else -1,
            "curriculum_n_stages": len(self.curriculum.stages) if self.curriculum else 0,
            "total_steps": self.curriculum.total_steps if self.curriculum else 0.0,
        }

    def _reset_one(self, slot: int, task_idx: int, salt: int) -> dict[str, Any]:
        li = task_idx % len(self.levels)
        lv = self.levels[li]
        g: BaseTextGame = self.game_factory()
        open_obs = g.reset(lv)
        self.slots[slot] = g
        self.slot_level_idx[slot] = li
        self.slot_ss_d0[slot] = -1
        self.slot_ss_rew[slot] = 0.0
        self.slot_sp_d0[slot] = -1

        single_step = int(self.cfg.get("single_step", 0))
        start_back = int(self.cfg.get("start_back", 0))
        start_back_prob = float(self.cfg.get("start_back_prob", 1.0))
        empty_think = bool(self.cfg.get("empty_think", True))

        if single_step or start_back > 0:
            h = self._mix_hash(li, salt)
            do_prefix = True
            if not single_step and start_back > 0 and start_back_prob < 1.0:
                u = (h >> 11) * (1.0 / 9007199254740992.0)
                if u >= start_back_prob:
                    do_prefix = False
                else:
                    h ^= h >> 33
                    h = (h * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
                    h ^= h >> 33
            if do_prefix:
                path = lv.get("oracle_actions")
                if not path:
                    path = g.oracle_solve_current() or []
                if path:
                    if start_back > 0:
                        m = 1 + (h % start_back)
                        k = max(0, len(path) - m)
                    else:
                        k = h % len(path)
                    ap = (
                        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        if empty_think
                        else "<|im_end|>\n<|im_start|>assistant\n"
                    )
                    for cmd in path[:k]:
                        obs = g.step(cmd)
                        open_obs += f"{ap}{cmd}<|im_end|>\n<|im_start|>user\n{obs}"
                        if g.is_done():
                            break
                    if not g.is_done():
                        self.slot_ss_d0[slot] = len(path) - k

        if float(self.cfg.get("solver_progress", 0.0)) > 0.0:
            rem = g.oracle_solve_current()
            self.slot_sp_d0[slot] = len(rem) if rem is not None else -1

        max_t = 1 if single_step else g.max_turns()
        cap = int(self.cfg.get("max_turns", 0))
        if not single_step and cap > 0 and cap < max_t:
            max_t = cap
        self.slot_max_turns[slot] = max_t

        done = g.is_done()
        return {
            "slot": slot,
            "obs": open_obs,
            "max_turns": max_t,
            "done": done,
            "label": level_label(lv, li),
            "outcome": self._compute_outcome(slot) if done else None,
        }

    def _step_one(self, slot: int, text: str) -> dict[str, Any]:
        g = self.slots[slot]
        hp0 = g.health_metric()
        # Strip optional Qwen3 <think>...</think> reasoning wrapper so --thinking=1 works cleanly
        clean_text = text
        if "</think>" in clean_text:
            clean_text = clean_text.split("</think>", 1)[1].strip()
        obs = g.step(clean_text)
        single_step = int(self.cfg.get("single_step", 0))
        if single_step:
            d0 = self.slot_ss_d0.get(slot, -1)
            r = 0.0
            if d0 > 0:
                oc = g.outcome()
                if g.is_done():
                    r = 1.0 if oc.true_solve else 0.0
                elif g.health_metric() >= hp0:
                    rem = g.oracle_solve_current()
                    if rem is not None:
                        d1 = len(rem)
                        if d1 == d0 - 1:
                            r = 1.0
                        elif single_step == 2 and d1 <= d0 and g.is_safe_probe_action(clean_text):
                            r = 0.5
                    else:
                        # Fallback when game has no live online solver: match pre-stored next oracle action
                        lv = self.levels[self.slot_level_idx[slot]]
                        path = lv.get("oracle_actions") or []
                        step_idx = len(path) - d0
                        if 0 <= step_idx < len(path) and clean_text.strip().lower() == path[step_idx].strip().lower():
                            r = 1.0
            self.slot_ss_rew[slot] = r

        done = g.is_done() or bool(single_step)
        return {
            "slot": slot,
            "obs": obs,
            "done": done,
            "outcome": self._compute_outcome(slot) if done else None,
        }

    def serve_forever(self) -> None:
        stdin = sys.stdin
        stdout = sys.stdout
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                op = req.get("op")
                if op == "init":
                    resp = self._handle_init(req)
                elif op == "sample":
                    assert self.curriculum is not None, "sample called without curriculum"
                    tasks = self.curriculum.sample(int(req.get("n", 1)), int(req.get("seed", 42)))
                    resp = {"ok": True, "tasks": tasks}
                elif op == "reset_batch":
                    salt = int(req.get("salt", 0))
                    items = [
                        self._reset_one(int(s["slot"]), int(s["task_idx"]), salt)
                        for s in req.get("slots", [])
                    ]
                    resp = {"ok": True, "items": items}
                elif op == "step_batch":
                    items = [
                        self._step_one(int(it["slot"]), str(it.get("text", "")))
                        for it in req.get("items", [])
                    ]
                    resp = {"ok": True, "items": items}
                elif op == "outcome":
                    slot = int(req["slot"])
                    resp = {"ok": True, "outcome": self._compute_outcome(slot)}
                elif op == "record":
                    if self.curriculum is not None:
                        self.curriculum.record(req.get("episodes", []))
                    resp = {
                        "ok": True,
                        "stage": self.curriculum.stage_idx if self.curriculum else -1,
                        "n_stages": len(self.curriculum.stages) if self.curriculum else 0,
                        "total_steps": self.curriculum.total_steps if self.curriculum else 0.0,
                    }
                elif op == "close":
                    try:
                        stdout.write('{"ok":true}\n')
                        stdout.flush()
                    except BrokenPipeError:
                        pass
                    break
                else:
                    resp = {"ok": False, "error": f"unknown op: {op}"}
            except Exception as exc:
                import traceback

                traceback.print_exc(file=sys.stderr)
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            try:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
            except BrokenPipeError:
                break
