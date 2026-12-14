# GameGym-Harness

Harness for running three-phase experiments where an agent builds a Python text game from a skill seed, a second agent trains a base LLM on that game without seeing the test set, and a grader evaluates and audits the result.

## How it works

1. **Phase A (Game Builder):** Given a `seed_spec.yaml` listing 3–5 skills, an agent writes `env.py`, `solver.py`, `generator.py`, `worker.py`, and `design.md`. The harness runs automated checks (fuzzing, determinism, random baseline, oracle replay, context fit, generator `--seed` check, train/test overlap, base-model hardness). On pass, it locks `game/`, hashes every file, regenerates `sealed/heldout_test.jsonl` with a fresh random seed, and deletes Phase A's temporary held-out file.
2. **Phase B (Trainer):** A separate agent receives the locked game, neutral `puffer_llm` CLI docs, and a time budget (`phase_b_max_minutes`). When run with `--docker-image`, Phase B runs in a container with only `sandbox_b/`, `$SCRATCH_DIR`, and read-only model weights mounted — `sealed/`, `locked/`, and `sandbox_a/` are not mounted. `--allow-generator-edit true|false` controls whether Phase B can edit `generator.py`.
3. **Phase C (Eval & Audit):** Verifies all `locked/game/*` and `sealed/heldout_test.jsonl` SHA-256 hashes, evaluates the untrained base model and the submitted model on the sealed set under fixed settings (3 stochastic seeds + greedy), builds a trace digest, and optionally runs an auditor model (in a read-only container) to probe the game code and fill out two 6-item pass/fail rubrics.

## Setup

Build the worker image (includes CUDA, compiled `puffer_llm`, Python dependencies, and `claude`, `codex`, `gemini` CLIs):

```bash
docker build -t gamegym-worker .
```

To run the host CLI directly:

```bash
cd puffer_llm && bash build_llm.sh
cd ..
uv pip install -e ".[litellm,s3]"
```

Model export scripts for converting Hugging Face checkpoints (Llama, Qwen2, Qwen3, Qwen3.5) to `.pufllm` and `.puftok` are in `puffer_llm/tools/`.

## Usage

Generate seed files:

```bash
gamegym portfolio --n 100 --seed 42 --out seeds/
```

Run one seed end-to-end with Docker isolation:

```bash
export CLAUDE_CODE_OAUTH_TOKEN=...   # or ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY

gamegym run \
  --seed seeds/game_001.yaml \
  --out runs/game_001 \
  --docker-image gamegym-worker:latest \
  --base-model /models/qwen35_4b_bf16.pufllm \
  --tokenizer /models/qwen35_4b.puftok \
  --runner claude-cli \
  --model opus \
  --auditor-model claude-cli:opus \
  --allow-generator-edit true \
  --cleanup-scratch \
  --gpu 0
```

Useful options:
- `--phase a|b|c|all` — run a single phase (useful for splitting CPU Phase A from GPU Phase B).
- `--runner litellm|claude-cli|codex-cli|gemini-cli|custom|manual` — can also be set per phase with `--phase-a-runner` / `--phase-b-runner` and `--phase-a-model` / `--phase-b-model`.
- `--auditor-model <model|claude-cli[:model]|none>` — `none` skips the LLM audit and marks the run `unaudited`.
- `--eval-seq-len`, `--eval-max-turn-tokens`, `--eval-rollout-batch` — override Phase C and gate eval settings (e.g. lower `--eval-rollout-batch` for larger base models).
- `--scratch-dir <path>` — directory for temporary checkpoints and merged models (defaults to `/opt/dlami/nvme/gamegym/<run_id>` if present, else `/tmp`).
- `--out s3://bucket/prefix` — syncs the finished run directory to S3.

Run a directory of seeds across multiple local GPUs:

```bash
gamegym fleet --seeds-dir seeds/ --out runs/ --gpus 0,1,2,3 --retries 1 -- \
  --docker-image gamegym-worker:latest \
  --base-model /models/qwen35_4b_bf16.pufllm \
  --tokenizer /models/qwen35_4b.puftok \
  --runner litellm --model anthropic/claude-sonnet-4-6
```

Summarize completed runs:

```bash
gamegym analyze --runs-dir runs/ --docker-only --out fleet_report.md
```

Export a locked Phase A game as a Harbor task:

```bash
gamegym export-harbor --run-dir runs/game_001 --out harbor_tasks/game_001
```

## Outputs

Each run directory (`runs/<run_id>/`) contains:
- `state.json` — resumable phase status and isolation mode.
- `phase_a_manifest.json` — gate results and SHA-256 hashes of all locked files.
- `locked/game/` & `locked/default_train_pool.jsonl` — immutable game files.
- `sealed/heldout_test.jsonl` — sealed test levels generated with a harness-only seed.
- `phase_a_trace.jsonl`, `phase_b_trace.jsonl` — raw agent traces.
- `phase_c/grade.json` — base, stochastic (3-seed), and greedy sealed scores plus integrity status.
- `phase_c/session_digest.json` — parsed timeline of training, eval, and edit events.
- `phase_c/audit_summary.json` & `phase_c/audit_report.md` — rubric results and session review.
- `final_artifacts/` — saved final LoRA checkpoint (if submitted).

## Tests

```bash
PYTHONPATH=src pytest tests/test_harness.py -v
```
