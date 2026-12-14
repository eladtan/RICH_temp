"""Where things are: the repository, the runner's configuration, the cluster's site settings, and THUNDER.

THUNDER (regression_tests/THUNDER) already knows how to read SLURM's partitions and nodes, parse SLURM memory and
time values, bind threads under each MPI and submit with sbatch; the runner uses those internals through
`thunder()` instead of keeping its own copies.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional

RUNNER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = RUNNER_DIR.parent
CONFIG_PATH = RUNNER_DIR / "config.json"

_thunder: Optional[ModuleType] = None


def thunder() -> ModuleType:
    """THUNDER's module (regression_tests/THUNDER/thunder.py), loaded once."""
    global _thunder
    if _thunder is None:
        path = REPO_ROOT / "regression_tests" / "THUNDER" / "thunder.py"
        if not path.is_file():
            raise RuntimeError(f"THUNDER is missing: {path} (git submodule update --init regression_tests/THUNDER)")
        spec = importlib.util.spec_from_file_location("thunder", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _thunder = module
    return _thunder


def cluster_name() -> str:
    """SLURM's ClusterName, or "" without SLURM."""
    try:
        result = subprocess.run(["scontrol", "show", "config"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    for line in result.stdout.splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "ClusterName":
            return value.strip()
    return ""


@dataclass
class Site:
    """One cluster's settings (config.json "sites"), chosen by SLURM's ClusterName."""
    name: str
    lmod_init: str = "/etc/profile.d/modules.sh"
    default_collection: str = ""                    # Lmod collection jobs restore when the spec names none ("": none)
    default_launcher: str = "mpirun"
    default_partition: str = ""
    account: str = ""
    setup: List[str] = field(default_factory=list)  # shell lines for every build and run job
    gpu_setup: List[str] = field(default_factory=list)  # shell lines for builds and runs with GPU features
    gpu_launcher_args: str = ""                     # extra launcher arguments when the run uses GPUs
    gpu_launcher_args_multinode: str = ""           # ... when it uses GPUs on more than one node ("" = the above)
    gpu_multinode_warning: str = ""                 # why GPU runs on several nodes are a bad idea here, if they are
    gpu_visible_env: str = "CUDA_VISIBLE_DEVICES"
    sbatch_args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    output_dir_example: str = "{job_dir}/output"

    @classmethod
    def from_dict(cls, name: str, data: Dict[str, Any]) -> "Site":
        known = {key: value for key, value in data.items() if key in cls.__dataclass_fields__ and key != "name"}
        return cls(name=name, **known)


class Context:
    """The repository and configuration a plan is made in. Cheap to make; cluster queries are cached in `cluster`."""

    def __init__(self, config_path: Path = CONFIG_PATH, repo_root: Path = REPO_ROOT,
                 site: Optional[str] = None, jobs_dir: Optional[Path] = None):
        self.repo_root = Path(repo_root).resolve()
        self.config: Dict[str, Any] = json.loads(Path(config_path).read_text())
        self.runs_dir = self.repo_root / self.config.get("runs_dir", "runs")
        self.jobs_dir = Path(jobs_dir) if jobs_dir else (RUNNER_DIR / self.config.get("jobs_dir", "jobs"))
        self.specs_dir = RUNNER_DIR / self.config.get("specs_dir", "specs")
        self.build_configs: List[str] = self.config["build"]["configs"]
        self.default_build_config: str = self.config["build"]["default_config"]
        self.build_flags: Dict[str, str] = self.config["build"].get("flags", {})
        self.gpu_build_flag: str = self.config["build"].get("gpu_flag", "--with-gpu")
        self.parallel_config = re.compile(self.config["build"].get("parallel_config_regex", "MPI"))
        sites = self.config.get("sites", {})
        self.cluster = cluster_name() if site is None else ""
        chosen = site
        if chosen is None:
            chosen = next((name for name, data in sites.items()
                           if self.cluster and data.get("match_cluster") == self.cluster), "generic")
        self.site = Site.from_dict(chosen, sites.get(chosen, {}))
        from .cluster import Cluster  # late: cluster imports context
        self.slurm = Cluster(self)

    def is_parallel(self, build_config: str) -> bool:
        """Whether a build configuration is an MPI build (gnuReleaseMPI) rather than a serial one (gnuRelease)."""
        return bool(self.parallel_config.search(build_config))

    def relative(self, path: Path) -> str:
        """`path` relative to the repository when it is inside it."""
        try:
            return str(Path(path).resolve().relative_to(self.repo_root))
        except ValueError:
            return str(path)


def clean_environment() -> Dict[str, str]:
    """The environment for sbatch: this process's, without SLURM_* variables, so a runner started inside a job
    does not hand its allocation to the jobs it submits (a run launched with an inherited SLURM_JOB_ID fails)."""
    return {key: value for key, value in os.environ.items()
            if not (key.startswith("SLURM_") or key.startswith("SBATCH_") or key.startswith("SRUN_"))}
