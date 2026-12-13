"""Neutral `.pufdata` v2 binary shard writer so Phase B can run `puffer_llm sft` on any game.

Matches `llm_multiturn_grpo.cu::run_golden_dungeon` header & array layout exactly:
  header: uint32[4] = {0x50554644 ('PUFD'), version=2, n_seqs, seq_len}
  arrays (each n_seqs * seq_len):
    int32   tok  (padded with pad_id)
    int32   tgt  (next token, -100 on pad/last)
    float32 msk  (1.0 on assistant target tokens, 0.0 elsewhere)
    int32   doc  (0 on active tokens, -1 on pad)
    int32   pos  (0..L-1 on active tokens, 0 on pad)
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Sequence

PUFDATA_MAGIC = 0x54444650  # 'PFDT' (matches llm_sft.cu)


def write_pufdata_v2(
    out_path: str | Path,
    sequences: Sequence[tuple[Sequence[int], Sequence[float]]],
    seq_len: int,
    pad_id: int = 151643,
) -> int:
    """Write `(token_ids, token_masks)` sequences to a `.pufdata` v2 file.

    Returns the number of sequences written (skipping empty or >seq_len sequences).
    """
    kept: list[tuple[Sequence[int], Sequence[float]]] = [
        (toks, msks) for toks, msks in sequences if 2 <= len(toks) <= seq_len and len(toks) == len(msks)
    ]
    if not kept:
        raise ValueError(f"No valid sequences within seq_len={seq_len}")

    n = len(kept)
    all_tok: list[int] = []
    all_tgt: list[int] = []
    all_msk: list[float] = []
    all_doc: list[int] = []
    all_pos: list[int] = []

    for toks, msks in kept:
        L = len(toks)
        for t in range(seq_len):
            all_tok.append(int(toks[t]) if t < L else pad_id)
            all_tgt.append(int(toks[t + 1]) if t + 1 < L else -100)
            all_msk.append(float(msks[t + 1]) if t + 1 < L else 0.0)
            all_doc.append(0 if t < L else -1)
            all_pos.append(t if t < L else 0)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = n * seq_len
    with open(out, "wb") as fh:
        fh.write(struct.pack("<4I", PUFDATA_MAGIC, 2, n, seq_len))
        fh.write(struct.pack(f"<{total}i", *all_tok))
        fh.write(struct.pack(f"<{total}i", *all_tgt))
        fh.write(struct.pack(f"<{total}f", *all_msk))
        fh.write(struct.pack(f"<{total}i", *all_doc))
        fh.write(struct.pack(f"<{total}i", *all_pos))
    return n
