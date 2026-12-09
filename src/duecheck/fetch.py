"""Download the UCI workbook from a pinned GitHub commit and verify its checksum.

The cloned repository is treated as untrusted: only the one workbook is copied out, nothing in it is executed,
and the clone lives in a temporary directory that is removed afterwards.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import config


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(paths: config.Paths | None = None, source: Path | None = None) -> Path:
    """Place the workbook at data/raw and return its path. `source` copies a local file instead of cloning."""
    paths = paths or config.Paths()
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    target = paths.raw_file
    if target.exists() and sha256(target) == config.SOURCE_SHA256:
        return target

    if source is None:
        with tempfile.TemporaryDirectory() as tmp:
            clone = Path(tmp) / "src"
            subprocess.run(["git", "init", "-q", str(clone)], check=True)
            subprocess.run(["git", "-C", str(clone), "remote", "add", "origin", config.SOURCE_REPO], check=True)
            subprocess.run(
                ["git", "-C", str(clone), "fetch", "-q", "--depth", "1", "origin", config.SOURCE_COMMIT], check=True
            )
            subprocess.run(["git", "-C", str(clone), "checkout", "-q", "FETCH_HEAD"], check=True)
            shutil.copyfile(clone / config.SOURCE_FILE, target)
    else:
        shutil.copyfile(source, target)

    digest = sha256(target)
    if digest != config.SOURCE_SHA256:
        target.unlink()
        raise ValueError(f"checksum mismatch: expected {config.SOURCE_SHA256}, got {digest}")
    return target
