"""Cloud-agnostic SCRATCH_DIR management and optional S3/local artifact sync."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path


def resolve_scratch_dir(run_id: str, explicit: str | None = None) -> Path:
    """Resolve fast ephemeral SCRATCH_DIR for temp checkpoints & merged 8GB models.

    Priority:
      1. Explicit `--scratch-dir` CLI arg
      2. `SCRATCH_DIR` environment variable
      3. `/opt/dlami/nvme/gamegym/<run_id>` (AWS DLAMI NVMe ephemeral mount, if writable)
      4. System temp dir `<tmp>/gamegym/<run_id>`
    """
    if explicit:
        base = Path(explicit)
    elif os.environ.get("SCRATCH_DIR"):
        base = Path(os.environ["SCRATCH_DIR"])
    elif Path("/opt/dlami/nvme").is_dir() and os.access("/opt/dlami/nvme", os.W_OK):
        base = Path("/opt/dlami/nvme") / "gamegym" / run_id
    else:
        base = Path(tempfile.gettempdir()) / "gamegym" / run_id
    base.mkdir(parents=True, exist_ok=True)
    return base


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_s3_uri(uri: str) -> bool:
    return uri.startswith("s3://")


def _parse_s3(uri: str) -> tuple[str, str]:
    rest = uri[5:]
    bucket, _, key = rest.partition("/")
    return bucket, key.strip("/")


def fetch_uri(src: str, local_dst: str | Path) -> Path:
    """Fetch a local path or `s3://bucket/key` file to `local_dst`."""
    dst = Path(local_dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if is_s3_uri(src):
        import boto3  # optional dependency `[s3]`

        bucket, key = _parse_s3(src)
        boto3.client("s3").download_file(bucket, key, str(dst))
        return dst
    shutil.copy2(src, dst)
    return dst


def sync_dir_to_uri(local_dir: str | Path, dst_uri: str, exclude_globs: tuple[str, ...] = ()) -> None:
    """Upload a local run directory to `s3://bucket/prefix` or copy to a local destination."""
    src = Path(local_dir)
    if is_s3_uri(dst_uri):
        import boto3

        bucket, prefix = _parse_s3(dst_uri)
        client = boto3.client("s3")
        for f in src.rglob("*"):
            if not f.is_file():
                continue
            rel = f.relative_to(src).as_posix()
            if any(f.match(g) for g in exclude_globs):
                continue
            key = f"{prefix}/{rel}" if prefix else rel
            client.upload_file(str(f), bucket, key)
    else:
        dst = Path(dst_uri)
        if dst.resolve() == src.resolve():
            return
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.rglob("*"):
            if not f.is_file():
                continue
            if any(f.match(g) for g in exclude_globs):
                continue
            target = dst / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
