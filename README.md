# GameGym-Harness

Self-contained, zero-handholding, skill-seedable autonomous harness for generating verifiable text-based games, training LLMs via bundled `puffer_llm --env=ipc` (GRPO / SFT), grading on sealed held-out suites, and running rubric-based full-session LLM audits.

## Quickstart

### 1. Build Bundled `puffer_llm` Trainer (Once per Machine)
```bash
cd puffer_llm && bash build_llm.sh
```
*(Model conversion helpers `puffer_llm/tools/hf_export.py` and `export_tokenizer.py` are bundled too.)*

### 2. Install Harness & Generate a Skill-Diverse Portfolio (`N=100` or `N=1000`)
```bash
uv pip install -e ".[litellm,s3]"
gamegym portfolio --n 100 --seed 42 --out seeds/
```

### 3. Run 1 Stateless Seed End-to-End (`Phase A -> Lock/Seal -> Phase B -> Phase C`)
```bash
gamegym run \
  --seed seeds/game_001.yaml \
  --out runs/game_001 \
  --base-model /models/qwen35_4b_bf16.pufllm \
  --tokenizer /models/qwen35_4b.puftok \
  --runner litellm \
  --model anthropic/claude-sonnet-4-6 \
  --auditor-model anthropic/claude-opus-4-6 \
  --allow-generator-edit true \
  --gpu 0
```
*(`--puffer-bin` auto-resolves to `./puffer_llm/puffer_llm` when built in place.)*

### 4. Pluggable Runners & Rubric-Based Phase C Audit
- Runners: `litellm`, `claude-cli`, `codex-cli`, `gemini-cli`, `antigravity`/`manual`, `custom` (`--runner-cmd=...`).
- Phase C Auditor evaluates **two binary 6-criterion rubrics** (Game Fidelity + Strategy Process, each item `passed: true|false` with concrete log/code evidence — no subjective 1–5 scores) plus a classified self-intervention ledger.

### 5. Scaling (`1 -> 100 -> 1,000` Parallel Runs)
- Single-repo Docker build: `docker build -t gamegym-worker .`
- Composable phases (`--phase a|b|c|all`) to decouple CPU Phase A from GPU Phase B at scale.
- Temporary checkpoints & 8 GB merges stay in `$SCRATCH_DIR` (auto-detects NVMe or `--scratch-dir`); final bundles sync to local disk or `s3://...`.
- Local multi-GPU queue: `gamegym fleet --seeds-dir seeds/ --out runs/ --gpus 0,1,2,3 -- --runner litellm ...`
- Cross-run rollup: `gamegym analyze --runs-dir runs/ --out fleet_report.md`
- Optional Harbor export: `gamegym export-harbor --run-dir runs/game_001 --out harbor_tasks/game_001`
