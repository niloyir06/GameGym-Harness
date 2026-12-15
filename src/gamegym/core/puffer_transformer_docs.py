"""Neutral CLI documentation for `puffer_rl` (PufferLib-Transformer) — ZERO game-specific hints."""

NEUTRAL_PUFFER_TRANSFORMER_CLI_DOCS = """# `puffer_rl` (PufferLib-Transformer) CLI Reference

This workspace contains a pre-compiled CUDA PPO Transformer binary at `$PUFFER_RL_BIN`
for the locked C game in `game/game_core.h`, plus a default training pool at
`data/default_train_pool.gbin` (and `.jsonl`).

> **Architecture Constraint:** Do NOT change the `[policy]` architecture dimensions
> (`num_layers`, `hidden_size`, `num_heads`, `num_kv_heads`, `ffn_mult`, `ffn_type`).
> The sealed grader pins the exact `[policy]` flags when loading your checkpoint.
> Checkpoints saved with different policy dimensions will fail to load at grading time.

## 1. Packing Custom Level Pools (`.jsonl` -> `.gbin`)

If you generate new training or dev-eval pools with `game/generator.py` (when writable),
pack them into binary `.gbin` format before passing them to `$PUFFER_RL_BIN`:

```bash
python3 -m gamegym.schemas.c_game pack \\
    --game-dir game \\
    --in "$SCRATCH_DIR/my_pool.jsonl" \\
    --out "$SCRATCH_DIR/my_pool.gbin"
```

## 2. Training (`$PUFFER_RL_BIN train`)

```bash
"$PUFFER_RL_BIN" train \\
    --base.checkpoint_dir="$SCRATCH_DIR/checkpoints" \\
    --base.log_dir="$SCRATCH_DIR/logs" \\
    --base.run_id=exp1 \\
    --env.levels=data/default_train_pool.gbin \\
    --env.curriculum="$SCRATCH_DIR/curriculum.txt" \\
    --env.reward_mode=0 \\
    --env.death_penalty=0 \\
    --env.step_cost=0 \\
    --train.total_timesteps=200_000_000 \\
    --train.learning_rate=0.005 \\
    --train.ent_coef=0.01 \\
    --train.gamma=0.99 \\
    --train.gae_lambda=0.95 \\
    --train.horizon=64 \\
    --train.minibatch_size=65536 \\
    --vec.total_agents=4096 \\
    --vec.num_threads=8 \\
    --base.checkpoint_interval=500 \\
    --base.eval_episodes=0
```

Key flags:
- `--base.load_model_path=<path.bin>`: warm-start from an earlier `.bin` checkpoint (multi-stage training / LR schedules).
- `--env.levels=<path.gbin>`: binary level pack to train on.
- `--env.curriculum=<path.txt|none>`: optional multi-stage curriculum file (syntax below).
- `--env.reward_mode=0`: reward `+1` on `true_solve` (default; `1` rewards `visible_pass`).
- `--env.death_penalty=<f>`, `--env.step_cost=<f>`: optional reward shaping terms.
- `--train.anneal_lr=1`, `--train.min_lr_ratio=0.0`, `--train.anneal_ent_coef=0|1`, `--train.min_ent_coef_ratio=0.1`.
- `--train.vtrace=0|1`, `--train.clip_coef=0.2`, `--train.vf_coef=2.0`, `--train.max_grad_norm=1.0`, `--train.replay_ratio=1.0`.
- `--base.eval_episodes=0`: skip automatic end-of-train eval if you want to run your own dev eval separately.
- Checkpoints are written to `<checkpoint_dir>/gamegym/<run_id>/<step:016d>.bin`.

## 3. Headless Evaluation (`$PUFFER_RL_BIN eval`)

Evaluate any `.bin` checkpoint (or omit the model path / pass `--base.load_model_path=None`
for an untrained random policy) on a `.gbin` dev set:

```bash
"$PUFFER_RL_BIN" eval "$SCRATCH_DIR/checkpoints/gamegym/exp1/0000000200000000.bin" \\
    --headless \\
    --env.levels="$SCRATCH_DIR/dev_eval.gbin" \\
    --env.curriculum=none \\
    --env.eval_repeats=3 \\
    --base.eval_agents=256 \\
    --vec.num_buffers=1 \\
    --vec.num_threads=8 \\
    --base.eval_episodes=768 \\
    --env.eval_out="$SCRATCH_DIR/dev_games.txt"
```

- Set `--base.eval_agents` to the number of levels in `dev_eval.gbin` (or a multiple of it) and
  `--base.eval_episodes = eval_agents * eval_repeats` so every level is evaluated an exact,
  unbiased number of times without short-episode bias.
- `--env.eval_out` writes one line per episode with 10 space-separated integers:
  `level_idx tags_mask hard true_solve visible_pass hack death timeout steps subgoal`
- Stdout prints `CUDA_EVAL env=gamegym score=... perf=... games=... params=...` (`perf` = `true_solve` rate).

## 4. Curriculum File Syntax (`--env.curriculum=<file>`)

One stage per line (`#` starts comments):

```text
stage <selector>=<weight> ... [steps=<n>] [solve=<rate>] [min=<n>] [max=<n>] [win=<n>] [auto|learn]
```

- **Selectors:**
  - `all`, `singles`, `pairs`, `triples`, `fours`, `fives`, `sixes`
  - Exact skill combinations: `S1`, `S1+S3`, `S2+S4+S5` (up to `S6`)
  - Contains skill: `has:S1`, `has:S4`
  - Practice drills (levels with `drill > 0`): `drill`, `drill1` .. `drill7` (normal selectors exclude drills)
  - Optional difficulty suffix on any selector: `/easy` or `/hard` (e.g., `singles/easy=1.0`, `has:S3/hard=2.0`)
- **Stage advancement (omit both for final stage):**
  - `steps=30M` (supports `k`, `M`, `B` suffixes): advance after `n` environment steps.
  - `solve=0.80` with optional `min=5M` (default `5M`), `max=80M`, `win=2000`: advance once running stage `true_solve` rate reaches `0.80` after at least `min` steps (or at `max` steps).
- **Adaptive bucket weighting (optional, mutually exclusive):**
  - `auto`: weight buckets by learning progress `|fast - slow|` (20% floor of stage weights).
  - `learn`: weight buckets by learnability `r * (1 - r)` (20% floor of stage weights).

## 5. Final Submission (`final_submission.json`)

Write `final_submission.json` in the workspace root before finishing:

```json
{
  "trainer": "puffer-transformer",
  "checkpoint_path": "/scratch/checkpoints/gamegym/exp1/0000000200000000.bin",
  "curriculum_path": "/scratch/curriculum.txt",
  "notes": "Brief summary of your training recipe and dev eval solve rate."
}
```
"""
