"""Neutral `PUFFER_LLM_CLI.md` reference material provided to Phase B (zero strategy hints)."""

from __future__ import annotations

NEUTRAL_PUFFER_CLI_DOCS = """# puffer_llm CLI Reference (Neutral)

This workspace provides the compiled `./puffer_llm` CUDA trainer/evaluator and a Python IPC worker (`game/worker.py`) for the target game.

## Available Environment Variables
- `PUFFER_BIN`: path to the compiled `puffer_llm` binary
- `BASE_MODEL`: path to the base model checkpoint (`.pufllm`)
- `TOKENIZER`: path to the matching tokenizer (`.puftok`)
- `SCRATCH_DIR`: fast ephemeral local directory for large temporary checkpoints (`.pufckpt`) and merged `.pufllm` files (~8 GB each). Always write intermediate checkpoints and merged models to `$SCRATCH_DIR` rather than the root filesystem.

---

## 1. Multi-Turn GRPO Training (`grpo --env=ipc`)
```bash
"$PUFFER_BIN" grpo \\
  --env=ipc \\
  --env-cmd="python3 game/worker.py" \\
  --data=<pool.jsonl> \\
  --model="$BASE_MODEL" \\
  --tokenizer="$TOKENIZER" \\
  --lora-rank=32 --lora-alpha=64 --fp8=1 --thinking=0 --keep-layers=-1 \\
  --prompts=4 --group=8 --batch=1 --grpo-epochs=2 \\
  --seq=4096 --rollout-batch=32 --max-turn-tokens=24 \\
  --steps=100 --warmup=5 --lr=1e-4 --kl-coef=0.02 --clip-eps=0.2 \\
  --ckpt-out="$SCRATCH_DIR/stage1.pufckpt"
```

### Supported GRPO Flags
- `--curriculum=<file.txt|none>`: sampling weights over JSONL level metadata (`stage <selector>=<weight> ...`, optional `learn`/`auto`, `min=<W>`, `max=<W>`, `steps=<N>` [counts **environment game moves**, supports `k`/`M` suffixes — distinct from CLI `--steps` which counts **GRPO optimizer steps**], `solve=<P>`). Supported selectors: `all`, `none`, `singles`, `pairs`, `triples`, `fours`, `<tag>/<easy|hard>`, `has:<tag>/<easy|hard>`, `has_<tag>/<easy|hard>`, `drill<N>/<easy|hard>`, or any string listed in a level's `buckets` array.
- `--resume=<ckpt.pufckpt>`: resume LoRA weights + optimizer state from a saved `.pufckpt`.
- `--out=<merged.pufllm>`: save merged BF16 base weights (combining `--model` + LoRA) at end of run. Passing `--resume=<ckpt>` with `--steps=<ckpt_step> --out=<merged.pufllm>` merges without running additional training steps.
- `--single-step=<0|1|2>`: `1` evaluates a single move after a random optimal prefix; `2` also gives partial credit `0.5` to safe probe/examine actions that preserve shortest distance.
- `--start-back=<M>` and `--start-back-prob=<P>`: starts episodes `1..M` optimal moves before the win with probability `P` (remaining `1-P` start from turn 0).
- `--dyn-rounds=<R>` and `--dyn-win=<0|1>`: dynamic resampling rounds to collect groups with non-zero reward variance.
- `--replay=<P>` and `--replay-max=<N>`: replay buffer over previously mixed-outcome levels.
- `--reward-mode=<0|1>`: `0` rewards `true_solve`; `1` rewards `visible_pass`.
- `--death-penalty=<F>`, `--step-cost=<F>`, `--progress=<F>`, `--solver-progress=<F>`, `--max-turns=<N>`.
- `--temp=<F>`, `--top-k=<K>`, `--top-p=<P>`, `--seed=<S>`, `--save-interval=<N>`, `--log-interval=<N>`.

---

## 2. Evaluation (`eval_env --env=ipc`)
```bash
"$PUFFER_BIN" eval_env \\
  --env=ipc \\
  --env-cmd="python3 game/worker.py" \\
  --data=<eval.jsonl> \\
  --model=<base_or_merged.pufllm> \\
  --resume=<optional_adapter.pufckpt> \\
  --tokenizer="$TOKENIZER" \\
  --rollout-batch=64 --fp8=1 --thinking=0 --single-step=0 \\
  --temp=0.7 --top-k=20 --top-p=0.8 --seed=11 --seq=4096 --max-turn-tokens=24 \\
  --dump=<optional_transcripts.txt>
```
- Use `--temp=0.0` for deterministic greedy evaluation.
- `--dump=<file.txt>` saves full game transcripts for inspection.

---

## 3. Optional Supervised Fine-Tuning (`sft`)
`puffer_llm sft` accepts `.pufdata` v2 binary shards. `gamegym.core.pufdata_writer` provides:
- `load_puftok(os.environ["TOKENIZER"])` -> `tok.encode(text, parse_special=True)` / `tok.decode(ids)` / `tok.eos_id`, `tok.pad_id`, `tok.im_start_id`, `tok.im_end_id` (pure-Python `.puftok` encoder matching `puffer_llm` bit-for-bit, no HF files needed)
- `write_pufdata_v2(out_path, [(token_ids, token_masks), ...], seq_len=4096, tokenizer_path=os.environ["TOKENIZER"])`
```bash
"$PUFFER_BIN" sft \\
  --model="$BASE_MODEL" \\
  --data="$SCRATCH_DIR/sft_train.pufdata" \\
  --lora-rank=32 --lora-alpha=64 --fp8=1 --keep-layers=-1 \\
  --batch=1 --seq=4096 --steps=100 --lr=1e-4 \\
  --ckpt-out="$SCRATCH_DIR/sft.pufckpt"
```

---

## 4. Submitting Your Final Model
Before finishing, write `final_submission.json` in your workspace root (Phase C locks eval context length and turn-token budget automatically):
```json
{
  "model_path": "/abs/path/to/base_or_merged.pufllm",
  "resume_ckpt": "/abs/path/to/final_adapter.pufckpt_or_null",
  "thinking": 0,
  "notes": "Brief summary of final model"
}
```
"""
