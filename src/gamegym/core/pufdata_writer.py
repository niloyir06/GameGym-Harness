"""Neutral `.pufdata` v2 binary shard writer & `.puftok` header reader for any model family.

Matches `puffer_llm/llm/llm_sft.cu` & `llm_tokenizer.cu` layouts bit-for-bit:
  .pufdata v2 header: uint32[4] = {0x54444650 ('PFDT'), version=2, n_seqs, seq_len}
    arrays (each n_seqs * seq_len): int32 tok, int32 tgt, float32 msk, int32 doc, int32 pos
  .puftok header: <2I12i (56 bytes), magic=0x4B544650 ('PFTK')
"""

from __future__ import annotations

import array
import re
import struct
from pathlib import Path
from typing import Any, Sequence

PUFDATA_MAGIC = 0x54444650  # 'PFDT' (matches llm_sft.cu)
PUFTOK_MAGIC = 0x4B544650   # 'PFTK' (matches llm_tokenizer.cu)

# Exact character classes matching `puffer_llm/llm/llm_tokenizer.cu`
_LET = r"A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02AF\u0370-\u052F\u4E00-\u9FFF"
_WS = r" \t\n\r\v\f\u00A0\u2000-\u200A\u202F\u205F\u3000"
_PRETOK_SINGLE_DIGIT = re.compile(
    rf"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n{_LET}0-9]?[{_LET}]+|[0-9]| ?[^{_WS}{_LET}0-9]+[\r\n]*|[{_WS}]*[\r\n]+|[{_WS}]+(?![^{_WS}])|[{_WS}]+"
)
_PRETOK_MULTI_DIGIT = re.compile(
    rf"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n{_LET}0-9]?[{_LET}]+|[0-9]{{1,3}}| ?[^{_WS}{_LET}0-9]+[\r\n]*|[{_WS}]*[\r\n]+|[{_WS}]+(?![^{_WS}])|[{_WS}]+"
)


class PufTokenizer:
    """Pure-Python `.puftok` BPE tokenizer matching `puffer_llm/llm/llm_tokenizer.cu` bit-for-bit."""

    def __init__(self, puftok_path: str | Path):
        data = Path(puftok_path).read_bytes()
        if len(data) < 56:
            raise ValueError(f"Truncated .puftok file: {puftok_path}")
        vals = struct.unpack_from("<2I12i", data, 0)
        if vals[0] != PUFTOK_MAGIC or vals[1] != 1:
            raise ValueError(f"Invalid .puftok magic/version: magic=0x{vals[0]:08x}, ver={vals[1]}")
        keys = (
            "magic", "version", "vocab_size", "num_merges", "num_special",
            "tok_blob_bytes", "sp_blob_bytes", "flags",
            "eos_id", "pad_id", "im_start_id", "im_end_id", "think_start_id", "think_end_id",
        )
        self.header: dict[str, int] = dict(zip(keys, vals))
        self.vocab_size = self.header["vocab_size"]
        self.eos_id = self.header["eos_id"]
        self.pad_id = self.header["pad_id"]
        self.im_start_id = self.header["im_start_id"]
        self.im_end_id = self.header["im_end_id"]
        self.think_start_id = self.header["think_start_id"]
        self.think_end_id = self.header["think_end_id"]

        off = 56
        self.byte_to_id: tuple[int, ...] = struct.unpack_from("<256i", data, off)
        off += 256 * 4

        n_off = self.vocab_size + 1
        self._tok_off: array.array = array.array("i")
        self._tok_off.frombytes(data[off : off + n_off * 4])
        off += n_off * 4

        tb = self.header["tok_blob_bytes"]
        self._tok_blob: bytes = data[off : off + tb]
        off += tb

        ns = self.header["num_special"]
        sp_entries = list(struct.iter_unpack("<3i", data[off : off + ns * 12])) if ns > 0 else []
        off += ns * 12

        sb = self.header["sp_blob_bytes"]
        sp_blob = data[off : off + sb]
        off += sb

        self._special_map: dict[str, int] = {}
        sp_patterns: list[str] = []
        for sp_id, sp_off, sp_len in sp_entries:
            if sp_len > 0:
                s = sp_blob[sp_off : sp_off + sp_len].decode("utf-8", errors="surrogateescape")
                if s not in self._special_map:
                    self._special_map[s] = sp_id
                    sp_patterns.append(re.escape(s))
        self._special_re = re.compile("(" + "|".join(sp_patterns) + ")") if sp_patterns else None

        nm = self.header["num_merges"]
        self._merges: dict[tuple[int, int], tuple[int, int]] = {}
        if nm > 0:
            merges = self._merges
            for rank, (l, r, m) in enumerate(struct.iter_unpack("<3i", data[off : off + nm * 12])):
                pair = (l, r)
                if pair not in merges:
                    merges[pair] = (rank, m)

        self._pretok = _PRETOK_SINGLE_DIGIT if (self.header["flags"] & 1) else _PRETOK_MULTI_DIGIT
        self._piece_cache: dict[bytes, tuple[int, ...]] = {}

    def _bpe_piece(self, piece: bytes) -> tuple[int, ...]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached
        b2i = self.byte_to_id
        ids = [b2i[b] for b in piece]
        merges = self._merges
        while len(ids) >= 2:
            best_rank = 1 << 30
            best_merged = -1
            best_pos = -1
            for i in range(len(ids) - 1):
                hit = merges.get((ids[i], ids[i + 1]))
                if hit is not None and hit[0] < best_rank:
                    best_rank, best_merged = hit
                    best_pos = i
            if best_pos < 0:
                break
            ids[best_pos] = best_merged
            del ids[best_pos + 1]
        res = tuple(ids)
        if len(self._piece_cache) < 65536:
            self._piece_cache[piece] = res
        return res

    def _encode_span(self, text: str, out: list[int]) -> None:
        for m in self._pretok.finditer(text):
            piece = m.group(0).encode("utf-8")
            if piece:
                out.extend(self._bpe_piece(piece))

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        """Encode `text` into exact `.puftok` token IDs (matching `LLMTokenizer::encode`)."""
        if not text:
            return []
        out: list[int] = []
        if not parse_special or self._special_re is None:
            self._encode_span(text, out)
            return out
        pos = 0
        smap = self._special_map
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                self._encode_span(text[pos : m.start()], out)
            out.append(smap[m.group(0)])
            pos = m.end()
        if pos < len(text):
            self._encode_span(text[pos:], out)
        return out

    def decode(self, ids: Sequence[int], skip_special: bool = False) -> str:
        """Decode token IDs back to UTF-8 text."""
        skip = {self.eos_id, self.im_start_id, self.im_end_id, self.pad_id} if skip_special else set()
        chunks: list[bytes] = []
        tok_off = self._tok_off
        tok_blob = self._tok_blob
        vs = self.vocab_size
        for tid in ids:
            t = int(tid)
            if 0 <= t < vs and t not in skip:
                chunks.append(tok_blob[tok_off[t] : tok_off[t + 1]])
        return b"".join(chunks).decode("utf-8", errors="replace")


_TOK_CACHE: dict[str, PufTokenizer] = {}


def load_puftok(puftok_path: str | Path) -> PufTokenizer:
    """Load (and cache) a `PufTokenizer` from a `.puftok` file."""
    key = str(Path(puftok_path).resolve())
    tok = _TOK_CACHE.get(key)
    if tok is None:
        tok = PufTokenizer(puftok_path)
        _TOK_CACHE[key] = tok
    return tok


def encode_puftok(puftok_path: str | Path, text: str, parse_special: bool = True) -> list[int]:
    """Convenience wrapper: encode `text` to token IDs using a `.puftok` file."""
    return load_puftok(puftok_path).encode(text, parse_special=parse_special)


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
