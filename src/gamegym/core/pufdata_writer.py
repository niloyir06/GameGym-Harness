"""Neutral `.pufdata` v2 binary shard writer & `.puftok` header reader for any model family.

Matches `puffer_llm/llm/llm_sft.cu` & `llm_tokenizer.cu` layouts bit-for-bit:
  .pufdata v2 header: uint32[4] = {0x54444650 ('PFDT'), version=2, n_seqs, seq_len}
    arrays (each n_seqs * seq_len): int32 tok, int32 tgt, float32 msk, int32 doc, int32 pos
  .puftok header: <2I12i (56 bytes), magic=0x4B544650 ('PFTK')
"""

from __future__ import annotations

import array
import struct
from pathlib import Path
from typing import Any, Sequence

PUFDATA_MAGIC = 0x54444650  # 'PFDT' (matches llm_sft.cu)
PUFTOK_MAGIC = 0x4B544650   # 'PFTK' (matches llm_tokenizer.cu)


def read_puftok_header(puftok_path: str | Path) -> dict[str, int]:
    """Read exact vocab & special token IDs from a `.puftok` binary header."""
    with open(puftok_path, "rb") as fh:
        raw = fh.read(56)
    if len(raw) < 56:
        raise ValueError(f"Truncated .puftok file: {puftok_path}")
    vals = struct.unpack("<2I12i", raw)
    if vals[0] != PUFTOK_MAGIC or vals[1] != 1:
        raise ValueError(f"Invalid .puftok magic/version: magic=0x{vals[0]:08x}, ver={vals[1]}")
    keys = (
        "magic",
        "version",
        "vocab_size",
        "num_merges",
        "num_special",
        "tok_blob_bytes",
        "sp_blob_bytes",
        "flags",
        "eos_id",
        "pad_id",
        "im_start_id",
        "im_end_id",
        "think_start_id",
        "think_end_id",
    )
    return dict(zip(keys, vals))


def resolve_pad_id(tokenizer_path: str | Path | None = None, pad_id: int | None = None) -> int:
    """Resolve exact `pad_id` from `.puftok` header (falling back to `eos_id` or explicit `pad_id`)."""
    if pad_id is not None:
        return int(pad_id)
    if tokenizer_path is not None:
        hdr = read_puftok_header(tokenizer_path)
        if hdr["pad_id"] >= 0:
            return int(hdr["pad_id"])
        if hdr["eos_id"] >= 0:
            return int(hdr["eos_id"])
    return 0


def write_pufdata_v2(
    out_path: str | Path,
    sequences: Sequence[tuple[Sequence[int], Sequence[float]]],
    seq_len: int,
    pad_id: int | None = None,
    tokenizer_path: str | Path | None = None,
) -> int:
    """Write `(token_ids, token_masks)` sequences to a `.pufdata` v2 file using flat C arrays.

    Pass `tokenizer_path` (e.g. `$TOKENIZER`) to auto-read the model's exact `pad_id`
    from the `.puftok` header (works across Qwen3.5, Qwen3, Qwen2.5, Llama-3, etc.).
    """
    eff_pad = resolve_pad_id(tokenizer_path=tokenizer_path, pad_id=pad_id)
    kept: list[tuple[Sequence[int], Sequence[float]]] = [
        (toks, msks) for toks, msks in sequences if 2 <= len(toks) <= seq_len and len(toks) == len(msks)
    ]
    if not kept:
        raise ValueError(f"No valid sequences within seq_len={seq_len}")

    n = len(kept)
    total = n * seq_len
    tok_arr = array.array("i", [eff_pad]) * total
    tgt_arr = array.array("i", [-100]) * total
    msk_arr = array.array("f", [0.0]) * total
    doc_arr = array.array("i", [-1]) * total
    pos_arr = array.array("i", [0]) * total

    for si, (toks, msks) in enumerate(kept):
        base = si * seq_len
        L = len(toks)
        tok_arr[base : base + L] = array.array("i", (int(x) for x in toks))
        tgt_arr[base : base + L - 1] = array.array("i", (int(toks[t + 1]) for t in range(L - 1)))
        msk_arr[base : base + L - 1] = array.array("f", (float(msks[t + 1]) for t in range(L - 1)))
        doc_arr[base : base + L] = array.array("i", [0] * L)
        pos_arr[base : base + L] = array.array("i", range(L))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        fh.write(struct.pack("<4I", PUFDATA_MAGIC, 2, n, seq_len))
        tok_arr.tofile(fh)
        tgt_arr.tofile(fh)
        msk_arr.tofile(fh)
        doc_arr.tofile(fh)
        pos_arr.tofile(fh)
    return n
