"""Identify the installed package consistently across numerical task runners."""

import hashlib
import json
from pathlib import Path
import subprocess

from llm_design_bench.evaluation.plan_types import PackageSourceIdentity


def package_source_identity() -> PackageSourceIdentity:
    """Hash installed Python sources; commit alone cannot identify dirty code."""
    package = Path(__file__).resolve().parents[1]
    sources = {
        path.relative_to(package).as_posix(): hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    checkout = package.parent.parent
    commit = None
    dirty = None
    if (checkout / ".git").exists():
        try:
            prefix = ["git", "-c", f"safe.directory={checkout.as_posix()}"]
            commit = subprocess.check_output(
                [*prefix, "rev-parse", "HEAD"],
                cwd=checkout,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    [*prefix, "status", "--porcelain"],
                    cwd=checkout,
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                ).strip()
            )
        except (OSError, subprocess.SubprocessError):
            pass
    encoded = json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "git_commit": commit, "git_dirty": dirty}
