"""Audit every available orbit header, narrow UTC requests, then resume downloads.

One continuous background job, not a scheduled monitor. No hourly acquisition is
resumed until the whole-period audit and immutable replacement plan succeed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
OUT = PROJECT / "results/rebuild_2026_11_30/time_alignment"
AUDIT = OUT / "full_orbit_audit_v1"
OLD_PLAN = PROJECT / "config/subdaily_download_plan.json"
NEW_PLAN = PROJECT / "config/subdaily_download_plan_narrow_v1.json"
SOURCES = [
    "scripts/inventory_orbit_times.py", "scripts/narrow_subdaily_plan.py",
    "scripts/download_subdaily_predictors.py", "run_subdaily_downloads.sh",
    "scripts/run_orbit_audit_pipeline.py",
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_status(state):
    state["updated_utc"] = now()
    path = OUT / "orbit_audit_pipeline_status.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(temporary, path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".orbit_audit_pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = {p: digest(PROJECT / p) for p in SOURCES}
        old_hash = digest(OLD_PLAN)
        state = {"state": "running", "started_utc": now(), "pid": os.getpid(),
                 "sources_sha256": hashes, "old_plan_sha256": old_hash,
                 "completed_stages": [], "current_stage": None}
        write_status(state)
        try:
            for dataset in ("cams", "era5"):
                check = subprocess.run(["systemctl", "--user", "is-active", "--quiet",
                                        f"phd-aod-subdaily-{dataset}.service"])
                if check.returncode == 0:
                    raise RuntimeError("Stop both download services before whole-period audit")
            stages = [
                ("scan_all_orbit_headers", [sys.executable, "-u", str(PROJECT / SOURCES[0]),
                     "--workers", "8", "--chunk-size", "500", "--out-dir", str(AUDIT), "--resume"]),
                ("create_narrow_utc_plan", [sys.executable, str(PROJECT / SOURCES[1]),
                     "--old-manifest", str(OLD_PLAN), "--audit-summary", str(AUDIT / "summary.json"),
                     "--output-manifest", str(NEW_PLAN)]),
                ("resume_narrow_downloads", ["bash", str(PROJECT / "run_subdaily_downloads.sh"), str(NEW_PLAN)]),
            ]
            for label, command in stages:
                if hashes != {p: digest(PROJECT / p) for p in SOURCES} or old_hash != digest(OLD_PLAN):
                    raise RuntimeError("Frozen audit/download sources or original plan changed")
                if label in ("scan_all_orbit_headers", "create_narrow_utc_plan") and NEW_PLAN.exists():
                    candidate = json.loads(NEW_PLAN.read_text())
                    migration = candidate.get("migration", {})
                    if (migration.get("audit_summary_sha256") != digest(AUDIT / "summary.json")
                            or migration.get("old_manifest_sha256") != old_hash
                            or migration.get("source_sha256") != hashes["scripts/narrow_subdaily_plan.py"]):
                        raise RuntimeError("Existing narrow plan belongs to another audit")
                    from scripts.narrow_subdaily_plan import audit_validation
                    audit_validation(json.loads(OLD_PLAN.read_text()), json.loads((AUDIT / "summary.json").read_text()))
                    print("Reusing verified immutable audit and narrow plan", flush=True)
                else:
                    state.update(current_stage=label)
                    write_status(state)
                    print(json.dumps({"stage": label, "started_utc": now()}), flush=True)
                    subprocess.run(command, cwd=PROJECT, check=True)
                state["completed_stages"].append(label)
                write_status(state)
            state.update(state="complete", current_stage=None, completed_utc=now(),
                         narrow_manifest=str(NEW_PLAN), narrow_manifest_sha256=digest(NEW_PLAN))
            write_status(state)
            return 0
        except Exception as exc:
            state.update(state="failed", error_type=type(exc).__name__, error=str(exc))
            write_status(state)
            print(json.dumps({"state": "failed", "error_type": type(exc).__name__, "error": str(exc)}), flush=True)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
