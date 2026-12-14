"""Submitting a planned job, and the jobs submitted so far.

A submission writes runner/jobs/<time>-<name>/ (spec.json, plan.json, volt.conf, build.sbatch, run.sbatch,
bind_gpus.sh) and submits from this process, never from inside a job: the build job first, then the run with
--dependency=afterok on it. The run executes <job dir>/rich, a hard link (or copy) of the built or given binary,
so rebuilding or replacing the original never touches a running job's executable.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .context import Context, clean_environment
from .plan import Plan, default_job_dir, make_plan
from .spec import JobSpec


@dataclass
class SubmitResult:
    ok: bool
    job_dir: str
    job_ids: Dict[str, str] = field(default_factory=dict)  # build/run -> SLURM id
    messages: List[str] = field(default_factory=list)
    plan: Optional[Dict] = None
    needs_confirmation: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)


def _sbatch(arguments: List[str], script: Path, cwd: Path, test_only: bool) -> (int, str, str):
    command = ["sbatch", "--parsable"] + (["--test-only"] if test_only else []) + arguments + [str(script)]
    result = subprocess.run(command, cwd=str(cwd), env=clean_environment(), capture_output=True, text=True)
    output = (result.stdout + result.stderr).strip()
    job_id = result.stdout.strip().split(";")[0] if result.returncode == 0 and not test_only else ""
    return result.returncode, job_id, output


def _link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def write_job_files(plan: Plan) -> Path:
    job_dir = Path(plan.job_dir)
    job_dir.mkdir(parents=True, exist_ok=False)
    (job_dir / "spec.json").write_text(json.dumps(plan.spec, indent=2) + "\n")
    (job_dir / "plan.json").write_text(json.dumps(plan.to_dict(), indent=2) + "\n")
    (job_dir / "volt.conf").write_text(plan.volt_config)
    (job_dir / "run.sbatch").write_text(plan.run_script)
    if plan.build_script:
        (job_dir / "build.sbatch").write_text(plan.build_script)
    if plan.bind_script:
        (job_dir / "bind_gpus.sh").write_text(plan.bind_script)
        (job_dir / "bind_gpus.sh").chmod(0o755)
    return job_dir


def submit(context: Context, spec: JobSpec, confirm_warnings: bool = False, dry_run: bool = False) -> SubmitResult:
    """Plan and submit. Errors stop it; warnings stop it unless `confirm_warnings`. `dry_run` writes nothing
    under jobs/ and asks SLURM whether it would take the job (sbatch --test-only)."""
    name = spec.name or spec.test or "rich"
    job_dir = Path(context.jobs_dir) / ".dryrun" if dry_run else default_job_dir(context, name)
    plan = make_plan(context, spec, job_dir)
    result = SubmitResult(False, "" if dry_run else str(job_dir), plan=plan.to_dict())
    if not plan.ok:
        result.messages = [f"error: {issue.message}" for issue in plan.errors]
        return result
    if plan.warnings and not confirm_warnings:
        result.needs_confirmation = True
        result.messages = [f"warning: {issue.message}" for issue in plan.warnings]
        return result
    if dry_run:
        shutil.rmtree(job_dir, ignore_errors=True)
    write_job_files(plan)
    try:
        if plan.spec["build"]["mode"] == "executable" and not dry_run:
            _link_or_copy(Path(plan.source_binary), job_dir / "rich")
        build_id = ""
        if plan.build_script:
            code, build_id, output = _sbatch([], job_dir / "build.sbatch", job_dir, dry_run)
            result.messages.append(f"build: {output}")
            if code != 0:
                return result
            if build_id:
                result.job_ids["build"] = build_id
        dependency = [f"--dependency=afterok:{build_id}", "--kill-on-invalid-dep=yes"] if build_id else []
        code, run_id, output = _sbatch(dependency, job_dir / "run.sbatch", job_dir, dry_run)
        result.messages.append(f"run: {output}")
        if code != 0:
            return result
        if run_id:
            result.job_ids["run"] = run_id
        result.ok = True
        if not dry_run:
            (job_dir / "job_ids.json").write_text(json.dumps(result.job_ids, indent=2) + "\n")
    finally:
        if dry_run:
            shutil.rmtree(job_dir, ignore_errors=True)
        elif not result.job_ids:  # nothing was submitted: leave no job directory behind
            shutil.rmtree(job_dir, ignore_errors=True)
            result.job_dir = ""
    return result


# ---------------------------------------------------------------------------------------------------------------
# Jobs submitted so far

def _states(job_ids: List[str]) -> Dict[str, str]:
    if not job_ids:
        return {}
    states: Dict[str, str] = {}
    try:
        result = subprocess.run(["sacct", "-n", "-X", "-P", "-o", "JobID,State,Elapsed,NodeList", "-j",
                                 ",".join(job_ids)], capture_output=True, text=True, timeout=30)
        for line in result.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 2 and parts[0] in job_ids:
                states[parts[0]] = " ".join(p for p in (parts[1], parts[2] if len(parts) > 2 else "",
                                                        parts[3] if len(parts) > 3 else "") if p and p != "None assigned")
    except (OSError, subprocess.TimeoutExpired):
        pass
    missing = [job for job in job_ids if job not in states]
    if missing:
        try:
            result = subprocess.run(["squeue", "-h", "-o", "%i|%T|%M|%R", "-j", ",".join(missing)],
                                    capture_output=True, text=True, timeout=30)
            for line in result.stdout.splitlines():
                parts = line.split("|")
                if parts and parts[0] in missing:
                    states[parts[0]] = " ".join(parts[1:])
        except (OSError, subprocess.TimeoutExpired):
            pass
    return states


def list_jobs(context: Context, limit: int = 30) -> List[Dict]:
    jobs_dir = Path(context.jobs_dir)
    if not jobs_dir.is_dir():
        return []
    entries = []
    for directory in sorted((d for d in jobs_dir.iterdir() if d.is_dir() and not d.name.startswith(".")),
                            reverse=True)[:limit]:
        ids_path = directory / "job_ids.json"
        ids = json.loads(ids_path.read_text()) if ids_path.is_file() else {}
        spec = json.loads((directory / "spec.json").read_text()) if (directory / "spec.json").is_file() else {}
        entries.append({"id": directory.name, "dir": str(directory), "job_ids": ids, "test": spec.get("test", ""),
                        "outputs": sorted(p.name for p in directory.glob("*.out"))})
    states = _states([job for entry in entries for job in entry["job_ids"].values()])
    for entry in entries:
        entry["states"] = {kind: states.get(job, "") for kind, job in entry["job_ids"].items()}
    return entries


def job_file(context: Context, job: str, name: str, tail: int = 200000) -> str:
    """A file of a job directory (outputs, scripts), its last `tail` bytes."""
    directory = (Path(context.jobs_dir) / job).resolve()
    path = (directory / name).resolve()
    if directory.parent != Path(context.jobs_dir).resolve() or path.parent != directory or not path.is_file():
        raise FileNotFoundError(name)
    with open(path, "rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - tail))
        return stream.read().decode(errors="replace")


def cancel(context: Context, job: str) -> str:
    ids_path = Path(context.jobs_dir) / job / "job_ids.json"
    if not ids_path.is_file():
        raise FileNotFoundError(job)
    ids = list(json.loads(ids_path.read_text()).values())
    result = subprocess.run(["scancel", *ids], capture_output=True, text=True)
    return (result.stdout + result.stderr).strip() or f"cancelled {' '.join(ids)}"
