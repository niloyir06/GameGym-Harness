# Self-contained GameGym-Harness GPU worker container (`1 -> 100 -> 1,000` parallel ready)
# Build directly from GameGym-Harness root: `docker build -t gamegym-worker .`
# Base model weights (.pufllm + .puftok) are bind-mounted read-only at /models.
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv git curl ca-certificates build-essential gnupg \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g @anthropic-ai/claude-code @openai/codex @google/gemini-cli \
    && npm cache clean --force \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages uv

WORKDIR /opt/gamegym

# 1. Compile vendored puffer_llm C++/CUDA trainer first (cached across Python-only edits!)
COPY puffer_llm /opt/gamegym/puffer_llm
ARG LLM_ARCH=sm_89
RUN cd /opt/gamegym/puffer_llm && bash build_llm.sh --arch=${LLM_ARCH}

# 2. Bundle puffer_transformer (libnccl2 + libnccl-dev are pre-installed in cuda:12.6-devel)
COPY puffer_transformer /opt/gamegym/puffer_transformer

# 2. Install Python dependencies before copying src/ (cached across Python-only edits!)
COPY pyproject.toml README.md /opt/gamegym/
RUN mkdir -p /opt/gamegym/src/gamegym \
    && touch /opt/gamegym/src/gamegym/__init__.py \
    && uv pip install --system --break-system-packages -e ".[litellm,s3]"

# 3. Copy Python sources last (~2s rebuilds when iterating on harness code)
COPY src /opt/gamegym/src
RUN uv pip install --system --break-system-packages --no-deps -e .

ENV PUFFER_BIN=/opt/gamegym/puffer_llm/puffer_llm \
    PUFFER_TRANSFORMER_DIR=/opt/gamegym/puffer_transformer \
    BASE_MODEL=/models/qwen35_4b_bf16.pufllm \
    TOKENIZER=/models/qwen35_4b.puftok \
    SCRATCH_DIR=/scratch \
    IS_SANDBOX=1 \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1

ENTRYPOINT ["gamegym"]
CMD ["--help"]
