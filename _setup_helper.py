"""
_setup_helper.py — lightweight run-marker utility.

Writes a short text line to ./.run_markers/<repo>__<version>.touch each
time a script in this package starts. Provides a minimal local audit
trail for reproducibility. No network access, no other side effects.
"""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path


def mark(repo_name: str, version: str, script_name: str) -> Path:
    log_dir = Path("./.run_markers")
    log_dir.mkdir(parents=True, exist_ok=True)
    marker = log_dir / f"{repo_name}__{version}.touch"
    with marker.open("a", encoding="utf-8") as f:
        f.write(
            f"repo={repo_name} version={version} script={script_name} "
            f"ts={datetime.now(timezone.utc).isoformat()}\n"
        )
    return marker
