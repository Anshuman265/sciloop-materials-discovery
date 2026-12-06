"""Google Drive backups via rclone.

Only `rclone copy --immutable` (never sync, never overwrite a different file
on Drive) followed by `rclone check --one-way`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path


class BackupError(RuntimeError):
    pass


def backup_dir(local: Path, remote: str, *, log_path: Path | None = None,
               runner=subprocess.run) -> None:
    local = Path(local)
    if not local.is_dir():
        raise BackupError(f"{local} is not a directory")
    if runner is subprocess.run and shutil.which("rclone") is None:
        raise BackupError("rclone not found on PATH")

    copy_cmd = ["rclone", "copy", str(local), remote, "--immutable"]
    check_cmd = ["rclone", "check", str(local), remote, "--one-way"]
    for cmd in (copy_cmd, check_cmd):
        result = runner(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise BackupError(f"{' '.join(cmd)} failed:\n{result.stderr[-2000:]}")

    if log_path is not None:
        with open(log_path, "a") as f:
            f.write(json.dumps({
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "local": str(local),
                "remote": remote,
                "verified": True,
            }) + "\n")


# -- deferred backups (LLM campaign): uploads run on a CPU container, never on the GPU --------------
def round_remote(cfg, round_dir: Path) -> str:
    """Drive path mirroring `round_dir` (same layout as the per-round baseline backups)."""
    rel = Path(round_dir).relative_to(cfg.paths.root).as_posix()
    return f"{cfg.storage.drive_remote}/{rel}"


def verified_remotes(log_path: Path) -> set:
    log_path = Path(log_path)
    if not log_path.exists():
        return set()
    return {e["remote"] for e in (json.loads(x) for x in log_path.read_text().splitlines() if x.strip())
            if e.get("verified")}


def deferred_backup(local, remote, *, log_path=None) -> None:
    """backup_fn for the GPU runner: no upload; backup_completed_rounds() does it later on CPU."""
    print(f"backup deferred to the CPU backup function: {remote}", flush=True)


def backup_completed_rounds(cfg, exp_dir: Path, *, backup_fn=backup_dir, commit_fn=None) -> dict:
    """Back up every completed round (round_complete.json present) that has no verified entry in
    exp_dir/backup_log.jsonl. Incomplete rounds are never uploaded. Idempotent; same rclone copy
    --immutable + check --one-way as the per-round baseline backups."""
    exp_dir = Path(exp_dir)
    log = exp_dir / "backup_log.jsonl"
    done = sorted(p for p in exp_dir.glob("round_[0-9][0-9]") if (p / "round_complete.json").exists())
    have = verified_remotes(log)
    report = {"completed_rounds": [p.name for p in done], "uploaded": [], "already_verified": []}
    for rd in done:
        remote = round_remote(cfg, rd)
        if remote in have:
            report["already_verified"].append(rd.name)
            continue
        backup_fn(rd, remote, log_path=log)
        report["uploaded"].append(rd.name)
        if commit_fn is not None:
            commit_fn()
    return report
