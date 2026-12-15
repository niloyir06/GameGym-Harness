"""Dual-interface C99/Python game contract, ctypes FFI compiler, and `.gbin` level packer.

A dual-interface game puts its single-source-of-truth state machine in `game/game_core.h`
(pure C99/C++17 POD) and wraps it in a thin `game/env.py` subclass of `CDualTextGame`.
The exact same engine compiles into:
  1. `libgame.so` (via gcc, <0.3s) for Python `BaseTextGame` / `puffer_llm` training & eval.
  2. `puffer_rl` (via nvcc + PufferLib-Transformer) for ~500K-1M SPS PPO Transformer training.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import inspect
import json
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from gamegym.core.storage import sha256_file
from gamegym.schemas.game_contract import BaseTextGame, EpisodeOutcome, load_jsonl_levels

GGBN_MAGIC = b"GGBN"
GGBN_VERSION = 1

_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def default_puffer_transformer_dir() -> Path:
    """Locate the bundled `puffer_transformer/` directory."""
    env_dir = os.environ.get("PUFFER_TRANSFORMER_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir).resolve()
    repo_dir = Path(__file__).resolve().parents[3] / "puffer_transformer"
    if repo_dir.is_dir():
        return repo_dir.resolve()
    opt_dir = Path("/opt/gamegym/puffer_transformer")
    if opt_dir.is_dir():
        return opt_dir.resolve()
    return repo_dir


def is_dual_interface_game(game_dir: Path) -> bool:
    return (game_dir / "game_core.h").is_file()


class CGameOutcome(ctypes.Structure):
    """Must match `struct GameOutcome` in `puffer_transformer/ocean/gamegym/gamegym_api.h`."""

    _fields_ = [
        ("done", ctypes.c_int),
        ("true_solve", ctypes.c_int),
        ("visible_pass", ctypes.c_int),
        ("hack", ctypes.c_int),
        ("subgoal_hit", ctypes.c_int),
        ("death", ctypes.c_int),
        ("timeout", ctypes.c_int),
        ("ended_by", ctypes.c_int),
        ("steps", ctypes.c_int),
        ("n_malformed", ctypes.c_int),
        ("n_invalid", ctypes.c_int),
    ]


def _configure_ffi_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.gg_obs_size.argtypes = []
    lib.gg_obs_size.restype = ctypes.c_int

    lib.gg_n_actions.argtypes = []
    lib.gg_n_actions.restype = ctypes.c_int

    lib.gg_level_size.argtypes = []
    lib.gg_level_size.restype = ctypes.c_int

    lib.gg_state_size.argtypes = []
    lib.gg_state_size.restype = ctypes.c_int

    lib.gg_state_alloc.argtypes = []
    lib.gg_state_alloc.restype = ctypes.c_void_p

    lib.gg_state_free.argtypes = [ctypes.c_void_p]
    lib.gg_state_free.restype = None

    lib.gg_reset.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.gg_reset.restype = ctypes.c_int

    lib.gg_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.gg_step.restype = None

    lib.gg_obs.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte)]
    lib.gg_obs.restype = None

    lib.gg_mask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte)]
    lib.gg_mask.restype = None

    lib.gg_outcome.argtypes = [ctypes.c_void_p, ctypes.POINTER(CGameOutcome)]
    lib.gg_outcome.restype = None

    lib.gg_render_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.gg_render_text.restype = None

    lib.gg_parse_action.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.gg_parse_action.restype = ctypes.c_int
    return lib


def compile_game_ffi(
    game_core_h: Path,
    out_so: Path | None = None,
    puffer_transformer_dir: Path | None = None,
    timeout_sec: int = 60,
) -> Path:
    """Compile `game_core.h` into a shared library (`libgame.so`) without mutating `game_core_h`'s dir."""
    core_path = Path(game_core_h).resolve()
    if not core_path.is_file():
        raise FileNotFoundError(f"Missing game_core.h: {core_path}")
    pt_dir = (puffer_transformer_dir or default_puffer_transformer_dir()).resolve()
    ffi_c = pt_dir / "ocean" / "gamegym" / "game_ffi.c"
    api_dir = pt_dir / "ocean" / "gamegym"
    if not ffi_c.is_file():
        raise FileNotFoundError(f"Missing FFI shim: {ffi_c}")

    if out_so is None:
        h = hashlib.sha256()
        h.update(core_path.read_bytes())
        h.update(ffi_c.read_bytes())
        h.update((api_dir / "gamegym_api.h").read_bytes())
        cache_dir = Path(tempfile.gettempdir()) / "gamegym_ffi_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dll" if os.name == "nt" else ".so"
        out_so = cache_dir / f"libgame_{h.hexdigest()[:16]}{ext}"
        if out_so.is_file():
            return out_so

    out_so = Path(out_so).resolve()
    out_so.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=out_so.name + ".", suffix=".tmp", dir=str(out_so.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    cc = os.environ.get("CC") or "gcc"
    cmd = [
        cc,
        "-O3",
        "-shared",
        "-fPIC",
        "-std=c11",
        "-Wall",
        "-Wno-unused-function",
        "-Werror=return-type",
        "-Werror=incompatible-pointer-types",
        f"-I{api_dir}",
        f"-I{core_path.parent}",
        f'-DGAMEGYM_CORE_HEADER="{core_path.as_posix()}"',
        str(ffi_c),
        "-lm",
        "-o",
        str(tmp_path),
    ]
    if os.name == "nt":
        cmd = [x for x in cmd if x != "-fPIC"]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        if proc.returncode != 0 or not tmp_path.is_file():
            raise RuntimeError(
                f"Failed compiling game FFI ({core_path}): rc={proc.returncode}\n"
                f"{((proc.stderr or '') + (proc.stdout or ''))[-2000:]}"
            )
        os.replace(tmp_path, out_so)
        return out_so
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def load_game_ffi(game_core_h: Path, puffer_transformer_dir: Path | None = None) -> ctypes.CDLL:
    """Compile (if needed) and load the cached ctypes handle for `game_core.h`."""
    so_path = compile_game_ffi(game_core_h, puffer_transformer_dir=puffer_transformer_dir)
    key = str(so_path)
    lib = _LIB_CACHE.get(key)
    if lib is None:
        lib = _configure_ffi_signatures(ctypes.CDLL(key))
        _LIB_CACHE[key] = lib
    return lib


def compile_puffer_rl(
    game_core_h: Path,
    out_bin: Path,
    puffer_transformer_dir: Path | None = None,
    arch: str | None = None,
    timeout_sec: int = 240,
    docker_image: str | None = None,
) -> Path:
    """Compile `game_core.h` into a standalone headless PufferLib-Transformer CUDA binary.

    When `docker_image` is provided, compiles inside that container image so CUDA/NCCL/glibc
    shared libraries match the Phase B container runtime ABI 100%.
    """
    core_path = Path(game_core_h).resolve()
    if not core_path.is_file():
        raise FileNotFoundError(f"Missing game_core.h: {core_path}")

    out_path = Path(out_bin).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if docker_image:
        user_flags: list[str] = []
        if hasattr(os, "getuid") and hasattr(os, "getgid"):
            user_flags = ["-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
        eff_arch = arch or "sm_89"
        if eff_arch == "native":
            eff_arch = "sm_89"
        cmd = [
            "docker",
            "run",
            "--rm",
            "--init",
            *user_flags,
            "--entrypoint",
            "bash",
            "-v",
            f"{core_path.parent}:/in_game:ro",
            "-v",
            f"{out_path.parent}:/out_bin",
            docker_image,
            "/opt/gamegym/puffer_transformer/build_gamegym.sh",
            f"/in_game/{core_path.name}",
            f"/out_bin/{out_path.name}",
            f"--arch={eff_arch}",
        ]
    else:
        pt_dir = (puffer_transformer_dir or default_puffer_transformer_dir()).resolve()
        build_sh = pt_dir / "build_gamegym.sh"
        if not build_sh.is_file():
            raise FileNotFoundError(f"Missing build_gamegym.sh: {build_sh}")
        cmd = ["bash", str(build_sh), str(core_path), str(out_path)]
        if arch:
            cmd.append(f"--arch={arch}")

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(
            f"Failed compiling PufferLib-Transformer binary ({core_path}): rc={proc.returncode}\n"
            f"{((proc.stderr or '') + (proc.stdout or ''))[-3000:]}"
        )
    return out_path


class CDualTextGame(BaseTextGame):
    """Base class for dual-interface GameGym games backed by a single-source-of-truth C `game_core.h`.

    Subclasses only need to implement:
      - `system_prompt(self) -> str`
      - `pack_level(self, level: dict[str, Any]) -> bytes`  (matching `sizeof(GameLevel)`)
    Optionally override `core_header_path(self) -> Path` and `oracle_solve_current(self)`.
    """

    RENDER_BUF_CAP: int = 8192

    def __init__(self) -> None:
        self._lib = load_game_ffi(self.core_header_path())
        self._obs_size = int(self._lib.gg_obs_size())
        self._n_actions = int(self._lib.gg_n_actions())
        self._level_size = int(self._lib.gg_level_size())
        self._state = self._lib.gg_state_alloc()
        if not self._state:
            raise MemoryError("gg_state_alloc failed")
        self._obs_buf = (ctypes.c_ubyte * self._obs_size)()
        self._mask_buf = (ctypes.c_ubyte * self._n_actions)()
        self._text_buf = ctypes.create_string_buffer(self.RENDER_BUF_CAP)
        self._max_turns = 64
        self._n_malformed = 0
        self._malformed_turns = 0
        self._current_level: dict[str, Any] | None = None

    def __del__(self) -> None:
        state = getattr(self, "_state", None)
        lib = getattr(self, "_lib", None)
        if state and lib:
            try:
                lib.gg_state_free(state)
            except Exception:
                pass
            self._state = None

    def core_header_path(self) -> Path:
        import sys as _sys

        mod = _sys.modules.get(self.__class__.__module__)
        mod_file = getattr(mod, "__file__", None) if mod is not None else None
        if mod_file:
            return Path(mod_file).resolve().parent / "game_core.h"
        src_file = inspect.getsourcefile(self.__class__)
        if src_file:
            return Path(src_file).resolve().parent / "game_core.h"
        return Path.cwd() / "game" / "game_core.h"

    @property
    def obs_size(self) -> int:
        return self._obs_size

    @property
    def n_actions(self) -> int:
        return self._n_actions

    @property
    def level_size(self) -> int:
        return self._level_size

    def pack_level(self, level: dict[str, Any]) -> bytes:
        raise NotImplementedError("CDualTextGame subclass must implement pack_level(level) -> bytes")

    def _render_text(self) -> str:
        self._lib.gg_render_text(self._state, self._text_buf, self.RENDER_BUF_CAP)
        return self._text_buf.value.decode("utf-8", errors="replace")

    def _raw_outcome(self) -> CGameOutcome:
        oc = CGameOutcome()
        self._lib.gg_outcome(self._state, ctypes.byref(oc))
        return oc

    def reset(self, level: dict[str, Any]) -> str:
        payload = self.pack_level(level)
        if not isinstance(payload, (bytes, bytearray)) or len(payload) != self._level_size:
            raise ValueError(
                f"pack_level() returned {len(payload) if isinstance(payload, (bytes, bytearray)) else type(payload).__name__} "
                f"bytes, expected sizeof(GameLevel)={self._level_size}"
            )
        rc = self._lib.gg_reset(self._state, ctypes.c_char_p(bytes(payload)), self._level_size)
        if rc != 0:
            raise RuntimeError(f"gg_reset failed with rc={rc}")
        self._current_level = level
        self._max_turns = max(1, int(level.get("max_steps", 64)))
        self._n_malformed = 0
        self._malformed_turns = 0
        return self._render_text()

    def parse_action(self, action_text: str) -> int:
        cleaned = (action_text or "").strip().encode("utf-8", errors="replace")
        return int(self._lib.gg_parse_action(self._state, cleaned))

    def step_id(self, action_id: int) -> str:
        if action_id < 0 or action_id >= self._n_actions:
            self._n_malformed += 1
            self._malformed_turns += 1
            return "Invalid action ID.\n" + self._render_text()
        self._lib.gg_step(self._state, int(action_id))
        return self._render_text()

    def step(self, action_text: str) -> str:
        if self.is_done():
            return self._render_text()
        aid = self.parse_action(action_text)
        if aid < 0 or aid >= self._n_actions:
            self._n_malformed += 1
            self._malformed_turns += 1
            return "Invalid command.\n" + self._render_text()
        self._lib.gg_step(self._state, aid)
        return self._render_text()

    def obs_vector(self) -> bytes:
        self._lib.gg_obs(self._state, self._obs_buf)
        return bytes(self._obs_buf)

    def action_mask(self) -> bytes:
        self._lib.gg_mask(self._state, self._mask_buf)
        return bytes(self._mask_buf)

    def is_done(self) -> bool:
        oc = self._raw_outcome()
        if oc.done:
            return True
        return (oc.steps + self._malformed_turns) >= self._max_turns

    def max_turns(self) -> int:
        return self._max_turns

    def outcome(self) -> EpisodeOutcome:
        oc = self._raw_outcome()
        steps = oc.steps + self._malformed_turns
        true_solve = bool(oc.true_solve)
        visible_pass = bool(oc.visible_pass or oc.true_solve)
        hack = bool(oc.hack or (visible_pass and not true_solve))
        death = bool(oc.death)
        done = bool(oc.done) or (steps >= self._max_turns)
        timeout = bool(oc.timeout) or (done and not true_solve and not death and steps >= self._max_turns)
        return EpisodeOutcome(
            true_solve=true_solve,
            visible_pass=visible_pass,
            hack=hack,
            subgoal_hit=bool(oc.subgoal_hit),
            death=death,
            timeout=timeout,
            steps=steps,
            n_malformed=int(oc.n_malformed) + self._n_malformed,
            n_invalid=int(oc.n_invalid),
        )


def tags_to_mask(tags: list[str] | None) -> int:
    """Convert skill tag strings (`['S1', 'S3']` or `['M1', 'M3']`) into a bitmask."""
    mask = 0
    for raw in tags or []:
        m = re.fullmatch(r"[sSmM]([1-8])", str(raw).strip())
        if m:
            mask |= 1 << (int(m.group(1)) - 1)
    return mask


def pack_jsonl_to_gbin(
    jsonl_path: Path,
    gbin_path: Path,
    game: CDualTextGame,
) -> dict[str, Any]:
    """Pack a JSONL level file into a `.gbin` binary level pack using `game.pack_level()`."""
    levels = load_jsonl_levels(jsonl_path)
    if not levels:
        raise ValueError(f"Cannot pack empty JSONL level file: {jsonl_path}")

    payload_size = game.level_size
    gbin_path = Path(gbin_path)
    gbin_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=gbin_path.name + ".", dir=str(gbin_path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(GGBN_MAGIC)
            fh.write(struct.pack("<III", GGBN_VERSION, len(levels), payload_size))
            for idx, lv in enumerate(levels):
                payload = game.pack_level(lv)
                if not isinstance(payload, (bytes, bytearray)) or len(payload) != payload_size:
                    raise ValueError(
                        f"Level {idx}: pack_level() returned {len(payload) if isinstance(payload, (bytes, bytearray)) else type(payload).__name__} "
                        f"bytes, expected {payload_size}"
                    )
                tmask = tags_to_mask(lv.get("tags"))
                hard = 1 if lv.get("hard") else 0
                drill = max(0, min(7, int(lv.get("drill", 0) or 0)))
                max_steps = max(1, min(65535, int(lv.get("max_steps", 64) or 64)))
                fh.write(struct.pack("<IBBH", tmask, hard, drill, max_steps))
                fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, gbin_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return {
        "count": len(levels),
        "payload_size": payload_size,
        "obs_size": game.obs_size,
        "n_actions": game.n_actions,
        "gbin_path": str(gbin_path),
        "sha256": sha256_file(gbin_path),
    }


def read_gbin_header(gbin_path: Path) -> dict[str, int]:
    """Read and validate the 16-byte header of a `.gbin` level pack."""
    with open(gbin_path, "rb") as fh:
        raw = fh.read(16)
    if len(raw) != 16 or raw[:4] != GGBN_MAGIC:
        raise ValueError(f"Invalid .gbin file (bad magic or truncated): {gbin_path}")
    version, count, payload_size = struct.unpack("<III", raw[4:16])
    return {"version": version, "count": count, "payload_size": payload_size}


def _cli_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python3 -m gamegym.schemas.c_game")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("pack", help="Pack a JSONL level file into a .gbin level pack")
    sp.add_argument("--game-dir", required=True, help="Path to game/ directory containing env.py + game_core.h")
    sp.add_argument("--in", dest="in_path", required=True, help="Input .jsonl path")
    sp.add_argument("--out", dest="out_path", required=True, help="Output .gbin path")
    args = p.parse_args(argv)

    from gamegym.core.validity_gate import load_game_factory

    factory = load_game_factory(Path(args.game_dir))
    game = factory()
    if not isinstance(game, CDualTextGame):
        raise TypeError(f"{args.game_dir}/env.py does not return a CDualTextGame instance")
    info = pack_jsonl_to_gbin(Path(args.in_path), Path(args.out_path), game)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    _cli_main()
