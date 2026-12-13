"""A job, as plain JSON: what to run, how to build it, the SLURM resources, the MPI, and where each VOLT feature
runs. Every field has a default, so a spec can name only what differs; `apply_overrides` sets fields from the
command line ("slurm.nodes=2", "feature.rich.hydro=gpu")."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List

from .features import DEFAULT, Setting


@dataclass
class Build:
    mode: str = "compile"           # compile: build runs/<test> with build_rich.sh; executable: use `executable`
    config: str = ""                # build_rich.sh configuration ("" = config.json's default)
    flags: List[str] = field(default_factory=list)  # extra build_rich.sh flags (--timing, --assert, ...)
    executable: str = ""            # mode=executable: the binary to run
    where: str = "separate"         # compile in a separate build job the run waits for, or in the run "job" itself
    partition: str = ""             # the build job's partition ("" = the run's)
    time: str = "00:10:00"          # the build job's time limit
    cpus: int = 0                   # the build job's cores (0 = a whole node of the build partition)


@dataclass
class Slurm:
    partition: str = ""             # "" = the site's default, else SLURM's default partition
    nodes: int = 1
    ntasks: int = 0                 # MPI ranks in all; 0 = nodes x ntasks_per_node
    ntasks_per_node: int = 0        # 0 = auto: the node's cores over cpus_per_task (one per socket when that is 0),
    #                                 or what ntasks needs
    cpus_per_task: int = 1          # cores per rank; 0 = the node's cores shared by its ranks
    gpus_per_task: int = 0          # GPUs per rank; 0 = what the GPU features ask for
    mem_per_rank: str = ""          # e.g. "4G" or "1500M"; a bare number is GB; "" = the partition's default
    time: str = ""                  # the run's time limit; "" = none of the runner's (the partition's limit)
    account: str = ""
    qos: str = ""
    exclusive: bool = True          # whole nodes (no other jobs on them)
    constraint: str = ""
    nodelist: str = ""
    exclude: str = ""
    extra: List[str] = field(default_factory=list)  # more #SBATCH arguments, e.g. "--signal=USR1@60"


MAIL_TYPES = ("BEGIN", "END", "FAIL", "REQUEUE", "TIME_LIMIT_80", "TIME_LIMIT", "ALL")


@dataclass
class Mail:
    enabled: bool = False
    user: str = ""                  # the address ("" = SLURM's default: your user name on the cluster)
    types: List[str] = field(default_factory=lambda: ["END", "FAIL"])  # when: MAIL_TYPES (FAIL also covers the build)


@dataclass
class Mpi:
    launcher: str = ""              # mpirun, srun, or a path to an mpirun ("" = the site's default)
    launcher_args: str = ""         # extra launcher arguments, e.g. "--mca btl self,vader"


@dataclass
class JobSpec:
    test: str = ""                  # directory under runs/
    name: str = ""                  # SLURM job name ("" = the test's name)
    arguments: Dict[str, str] = field(default_factory=dict)  # the test's ArgumentParser arguments: name -> value
    args: str = ""                  # more program arguments, as typed (after `arguments`)
    workdir: str = ""               # where the program runs ("" = runs/<test>)
    env: Dict[str, str] = field(default_factory=dict)
    module_collection: str = ""     # Lmod collection to restore first ("" = the site's default; "none" = none)
    modules: List[str] = field(default_factory=list)  # Lmod modules to load after it, in order (the MPI is among
    #                                                    the collection's modules and these)
    setup: List[str] = field(default_factory=list)    # more shell lines before the build and the run
    build: Build = field(default_factory=Build)
    slurm: Slurm = field(default_factory=Slurm)
    mpi: Mpi = field(default_factory=Mpi)
    mail: Mail = field(default_factory=Mail)
    features: Dict[str, Setting] = field(default_factory=dict)  # feature -> what it sets; others inherit

    # ---- JSON -------------------------------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["features"] = {name: setting.to_dict() for name, setting in self.features.items()
                            if not setting.is_empty()}
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobSpec":
        data = copy.deepcopy(data or {})
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown job fields: {', '.join(sorted(unknown))}")
        spec = cls()
        old_mpi_module = (data.get("mpi") or {}).pop("module", "")  # specs from before collections
        if old_mpi_module and old_mpi_module != "none":
            data["modules"] = [old_mpi_module] + [m for m in data.get("modules", []) if m != old_mpi_module]
        for section, kind in (("build", Build), ("slurm", Slurm), ("mpi", Mpi), ("mail", Mail)):
            values = data.pop(section, None) or {}
            bad = set(values) - {f.name for f in fields(kind)}
            if bad:
                raise ValueError(f"unknown {section} fields: {', '.join(sorted(bad))}")
            setattr(spec, section, kind(**values))
        features = data.pop("features", None) or {}
        spec.features = {(DEFAULT if name in ("", "default") else name): Setting.from_value(value)
                         for name, value in features.items()}
        for key, value in data.items():
            setattr(spec, key, value)
        spec.env = {str(k): str(v) for k, v in (spec.env or {}).items()}
        spec.arguments = {str(k).lstrip("-"): ("true" if v is True else str(v))
                          for k, v in (spec.arguments or {}).items() if v not in (None, False, "")}
        return spec

    @classmethod
    def load(cls, path: Path) -> "JobSpec":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    # ---- command-line overrides -------------------------------------------------------------------------------
    def apply_overrides(self, assignments: List[str]) -> None:
        """Set fields from "key=value" texts:
             test=RMTV  arg.n=96  arg.octant=true  args="--extra 1"  slurm.nodes=2  build.mode=executable  module_collection=rich
             env.RICH_OUTPUT_DIR=/path  modules+=openmpi/5.0.1/gcc/12.2.0  slurm.extra+=--mail-type=END
             feature.default=openmp:8  feature.rich.hydro=gpu  feature.rich=threads:4  feature.storm=inherit
        """
        for assignment in assignments:
            key, sep, value = assignment.partition("=")
            if not sep:
                raise ValueError(f"'{assignment}': expected key=value")
            append = key.endswith("+")
            key = key.rstrip("+").strip()
            if key.startswith("feature.") or key.startswith("features."):
                name = key.split(".", 1)[1]
                name = DEFAULT if name in ("", "default") else name
                setting = Setting.parse(value)
                if setting.is_empty():
                    self.features.pop(name, None)
                elif setting.backend is None and name in self.features:  # threads:N keeps the backend
                    self.features[name].threads = setting.threads
                else:
                    self.features[name] = setting
                continue
            if key.startswith("env."):
                self.env[key[4:]] = value
                continue
            if key.startswith("arg.") or key.startswith("arguments."):
                name = key.split(".", 1)[1].lstrip("-")
                if value == "":
                    self.arguments.pop(name, None)
                else:
                    self.arguments[name] = value
                continue
            target: Any = self
            parts = key.split(".")
            for part in parts[:-1]:
                if not hasattr(target, part):
                    raise ValueError(f"unknown field '{key}'")
                target = getattr(target, part)
            last = parts[-1]
            if not hasattr(target, last) or isinstance(getattr(target, last), (dict,)) or last == "features":
                raise ValueError(f"unknown field '{key}'")
            current = getattr(target, last)
            if isinstance(current, list):
                setattr(target, last, (current if append else []) + ([value] if value else []))
            elif isinstance(current, bool):
                setattr(target, last, value.strip().lower() in ("1", "true", "yes", "on"))
            elif isinstance(current, int):
                setattr(target, last, int(value))
            else:
                setattr(target, last, value)
