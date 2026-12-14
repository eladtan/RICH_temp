"""What the cluster offers: SLURM partitions and their nodes (through THUNDER's scontrol helpers), the MPI
modules Lmod has, and what an existing executable was built with."""

from __future__ import annotations

import getpass
import os
import re
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .context import thunder

# an MPI module by its name (the first component: vtk/openmpi/... is VTK built with Open MPI, not an MPI)
MPI_MODULE = re.compile(r"^(open-?mpi|mpich|mvapich2?|impi|intel-?mpi|intelmpi|cray-mpich|hpcx|mpi)(/|$|-)",
                        re.I)


@dataclass
class NodeType:
    """Nodes with the same hardware."""
    cores: int            # physical cores
    sockets: int
    cores_per_socket: int
    threads_per_core: int
    memory_mb: int        # 0 when SLURM does not know (RealMemory=1)
    gpus: int
    gpu_type: str
    count: int = 0
    names: List[str] = field(default_factory=list)


@dataclass
class Partition:
    name: str
    default: bool
    state: str
    max_time: str          # SLURM's text, "UNLIMITED" or "1-00:00:00"
    max_time_seconds: int  # 0 when unlimited
    max_nodes: int         # 0 when unlimited
    total_nodes: int
    node_types: List[NodeType]
    qos: str = ""
    default_time: str = ""                                  # "" when SLURM has none (a job then gets max_time)
    features: Dict[str, int] = field(default_factory=dict)  # node feature -> how many of its nodes have it

    def to_dict(self) -> Dict:
        data = asdict(self)
        for node_type in data["node_types"]:
            node_type["names"] = node_type["names"][:6]
        return data

    @property
    def has_gpus(self) -> bool:
        return any(node_type.gpus > 0 for node_type in self.node_types)

    def restricted(self, names: List[str], excluded: bool = False) -> "Partition":
        """The partition with only the node types of `names` (or without them, when `excluded`)."""
        chosen = set(names)
        types = []
        for kind in self.node_types:
            kept = [n for n in kind.names if (n in chosen) != excluded]
            if kept:
                types.append(NodeType(kind.cores, kind.sockets, kind.cores_per_socket, kind.threads_per_core,
                                      kind.memory_mb, kind.gpus, kind.gpu_type, len(kept), kept))
        return Partition(self.name, self.default, self.state, self.max_time, self.max_time_seconds, self.max_nodes,
                         sum(t.count for t in types), types, self.qos, self.default_time, self.features)

    def smallest(self) -> Optional[NodeType]:
        """The node type a job must fit on when it may land on any node of the partition."""
        if not self.node_types:
            return None
        known_memory = [t.memory_mb for t in self.node_types if t.memory_mb > 0]
        smallest = min(self.node_types, key=lambda t: (t.cores, t.gpus))
        return NodeType(min(t.cores for t in self.node_types), smallest.sockets,
                        min(t.cores_per_socket for t in self.node_types), smallest.threads_per_core,
                        min(known_memory) if known_memory else 0, min(t.gpus for t in self.node_types),
                        smallest.gpu_type, sum(t.count for t in self.node_types))


@dataclass
class Node:
    name: str
    state: str             # idle, mixed, allocated, down, drain... (lower case, without SLURM's flags)
    partitions: List[str]
    features: List[str]
    cores: int
    gpus: int
    gpu_type: str
    memory_mb: int


def constraint_terms(constraint: str) -> List[List[str]]:
    """A SLURM --constraint as alternatives of features that must all be present: "a&b|c" -> [[a, b], [c]]
    (brackets and counts, "[a|b]" and "a*2", are read as plain alternatives and features)."""
    text = re.sub(r"\*\d+", "", constraint.replace("[", "").replace("]", ""))
    return [[f.strip() for f in alternative.split("&") if f.strip()]
            for alternative in text.split("|") if alternative.strip()]


def matches_constraint(features: List[str], terms: List[List[str]]) -> bool:
    return any(all(f in features for f in alternative) for alternative in terms)


def _gres_gpus(gres: str) -> Tuple[int, str]:
    """(count, type) from SLURM's Gres, e.g. gpu:l40s:2(S:0-1) or gpu:4."""
    total, kind = 0, ""
    for item in gres.split(","):
        match = re.match(r"gpu(?::([A-Za-z0-9_\-.]+))?:(\d+)", item.strip())
        if match:
            total += int(match.group(2))
            kind = match.group(1) or kind
    return total, kind


class Cluster:
    """SLURM and Lmod queries, cached for a few minutes (the GUI asks often)."""

    TTL = 300

    def __init__(self, context):
        self.context = context
        self._cache: Dict[str, Tuple[float, object]] = {}

    def _cached(self, key: str, compute):
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < self.TTL:
            return hit[1]
        value = compute()
        self._cache[key] = (time.time(), value)
        return value

    # ---- SLURM ------------------------------------------------------------------------------------------------
    def partitions(self) -> List[Partition]:
        return self._cached("partitions", self._partitions)

    def partition(self, name: str) -> Optional[Partition]:
        if not name:
            return next((p for p in self.partitions() if p.default), None)
        return next((p for p in self.partitions() if p.name == name), None)

    def nodes(self) -> List[Node]:
        """Every node with its state and features (cached briefly: states change)."""
        hit = self._cache.get("nodes")
        if hit and time.time() - hit[0] < 30:
            return hit[1]
        value = [entry[0] for entry in self._node_records()]
        self._cache["nodes"] = (time.time(), value)
        return value

    def _node_records(self) -> List[Tuple[Node, tuple]]:
        """(node, hardware key) for every node SLURM has."""
        t = thunder()
        try:
            records = t._scontrol_show("node")
        except Exception:  # no SLURM here
            return []
        result = []
        for record in records:
            cpus = int(t._scontrol_field(record, "CPUTot") or 0)
            threads_per_core = max(1, int(t._scontrol_field(record, "ThreadsPerCore") or 1))
            sockets = max(1, int(t._scontrol_field(record, "Sockets") or 1))
            boards = max(1, int(t._scontrol_field(record, "Boards") or 1))
            cores_per_socket = int(t._scontrol_field(record, "CoresPerSocket") or 0)
            cores = cpus // threads_per_core
            if cores_per_socket <= 0:
                cores_per_socket = max(1, cores // (sockets * boards))
            memory = t.parse_slurm_memory_mb(t._scontrol_field(record, "RealMemory"))
            memory = memory if memory > 1 else 0
            gpus, gpu_type = _gres_gpus(t._scontrol_field(record, "Gres"))
            state = re.split(r"[+*~#!%$@^-]", t._scontrol_field(record, "State").lower())[0]
            node = Node(name=t._scontrol_field(record, "NodeName"), state=state,
                        partitions=[p for p in t._scontrol_field(record, "Partitions").split(",") if p],
                        features=[f for f in t._scontrol_field(record, "AvailableFeatures").split(",")
                                  if f and f != "(null)"],
                        cores=cores, gpus=gpus, gpu_type=gpu_type, memory_mb=memory)
            result.append((node, (cores, sockets * boards, cores_per_socket, threads_per_core, memory, gpus,
                                  gpu_type)))
        return result

    def _partitions(self) -> List[Partition]:
        t = thunder()
        try:
            partition_records = t._scontrol_show("partition")
        except Exception:  # no SLURM here
            return []
        node_types: Dict[str, Dict[tuple, NodeType]] = {}
        features: Dict[str, Dict[str, int]] = {}
        for node, key in self._node_records():
            for partition in node.partitions:
                kind = node_types.setdefault(partition, {}).setdefault(key, NodeType(*key))
                kind.count += 1
                kind.names.append(node.name)
                counts = features.setdefault(partition, {})
                for feature in node.features:
                    counts[feature] = counts.get(feature, 0) + 1
        partitions = []
        for record in partition_records:
            name = t._scontrol_field(record, "PartitionName")
            max_time = t._scontrol_field(record, "MaxTime") or "UNLIMITED"
            try:
                seconds = 0 if max_time.upper() in ("UNLIMITED", "INFINITE") else t.parse_slurm_time_limit(max_time)
            except Exception:
                seconds = 0
            max_nodes = t._scontrol_field(record, "MaxNodes")
            qos = t._scontrol_field(record, "QoS")
            default_time = t._scontrol_field(record, "DefaultTime")
            partitions.append(Partition(
                name=name, default=t._scontrol_field(record, "Default").upper() == "YES",
                state=t._scontrol_field(record, "State"), max_time=max_time, max_time_seconds=seconds,
                max_nodes=int(max_nodes) if max_nodes.isdigit() else 0,
                total_nodes=int(t._scontrol_field(record, "TotalNodes") or 0),
                node_types=sorted(node_types.get(name, {}).values(), key=lambda k: -k.count),
                qos="" if qos in ("N/A", "(null)") else qos,
                default_time="" if default_time.upper() in ("", "NONE", "N/A") else default_time,
                features=dict(sorted(features.get(name, {}).items()))))
        return partitions

    def access(self) -> Dict:
        """What the user may submit with (sacctmgr): their default account, their associations (account,
        partition ("" = any), allowed QOS, default QOS) and the limits of those QOS. Empty without accounting."""
        def compute():
            user = os.environ.get("USER") or getpass.getuser()
            def sacctmgr(*args: str) -> List[List[str]]:
                try:
                    result = subprocess.run(["sacctmgr", "-nP", *args], capture_output=True, text=True, timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    return []
                return [line.split("|") for line in result.stdout.splitlines() if line.strip()]
            users = sacctmgr("show", "user", user, "format=defaultaccount")
            associations = [{"account": row[0], "partition": row[1],
                             "qos": [q for q in row[2].split(",") if q], "default_qos": row[3]}
                            for row in sacctmgr("show", "assoc", f"user={user}",
                                                "format=account,partition,qos,defaultqos") if len(row) >= 4]
            names = sorted({q for a in associations for q in a["qos"] + [a["default_qos"]] if q})
            limits = {}
            if names:
                tres = lambda text: {k: int(v) for k, v in (i.split("=", 1) for i in text.split(",") if "=" in i)
                                     if v.isdigit()}
                for row in sacctmgr("show", "qos", ",".join(names), "format=name,maxwall,maxtrespu,grptres,maxjobspu,"
                                    "maxsubmitpu"):
                    if len(row) >= 6:
                        limits[row[0]] = {
                            "max_wall": row[1],
                            "max_tres_per_user": tres(row[2]),   # e.g. {"cpu": 128, "gres/gpu": 0}
                            "group_tres": tres(row[3]),          # all running jobs under the QOS together
                            "max_jobs_per_user": int(row[4]) if row[4].isdigit() else 0,
                            "max_submit_per_user": int(row[5]) if row[5].isdigit() else 0}
            return {"user": user, "default_account": users[0][0] if users and users[0] else "",
                    "associations": associations, "qos_limits": limits}
        return self._cached("access", compute)

    def partition_access(self, partition: str) -> Dict:
        """The accounts and QOS the user may use on `partition`, with the defaults and the QOS limits."""
        access = self.access()
        mine = [a for a in access.get("associations", []) if a["partition"] in ("", partition)]
        accounts = sorted({a["account"] for a in mine})
        default_account = access.get("default_account", "")
        if default_account not in accounts:
            default_account = accounts[0] if accounts else ""
        qos: Dict[str, List[str]] = {}
        default_qos: Dict[str, str] = {}
        for a in mine:
            qos.setdefault(a["account"], [])
            qos[a["account"]] += [q for q in a["qos"] if q not in qos[a["account"]]]
            if a["default_qos"]:
                default_qos[a["account"]] = a["default_qos"]
        return {"accounts": accounts, "default_account": default_account, "qos": qos, "default_qos": default_qos,
                "qos_limits": access.get("qos_limits", {})}

    def hostnames(self, expression: str) -> List[str]:
        """Node names of a SLURM host list ("d26g[1-4],gpul40sg1")."""
        try:
            result = subprocess.run(["scontrol", "show", "hostnames", expression], capture_output=True, text=True,
                                    timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return []
        return result.stdout.split()

    # ---- Lmod -------------------------------------------------------------------------------------------------
    def lmod(self, command: str) -> str:
        """Output of a `module` command in a login shell with Lmod initialized."""
        init = shlex.quote(self.context.site.lmod_init)
        script = f"source {init} >/dev/null 2>&1; {command}"
        try:
            result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return result.stdout + result.stderr

    def available_modules(self) -> List[str]:
        """Every module Lmod offers (`module -t avail`), without the directory entries."""
        def compute():
            names = []
            for line in self.lmod("module -t avail 2>&1").splitlines():
                line = line.strip()
                if not line or line.endswith("/") or line.endswith(":") or " " in line:
                    continue
                names.append(re.sub(r"\(.*\)$", "", line))
            return sorted(set(names), key=str.lower)
        return self._cached("available_modules", compute)

    def has_module(self, name: str) -> bool:
        """Whether `module load name` finds a module: a full name, or a family ("gcc") Lmod picks a version of."""
        available = self.available_modules()
        return not available or any(m == name or m.startswith(name + "/") for m in available)

    def collections(self) -> List[str]:
        """The user's saved module collections (`module savelist`)."""
        def compute():
            return [line.strip() for line in self.lmod("module -t savelist 2>&1").splitlines()
                    if re.fullmatch(r"[\w.+-]+", line.strip())]
        return self._cached("collections", compute)

    def collection_modules(self, name: str) -> List[str]:
        """The modules `module restore name` loads, in order and with the versions it loads: from the saved
        collection (~/.lmod.d/<name>, which records the full names; `module describe` shows only what was typed,
        e.g. "gcc" for gcc/15.1.0), else from `module describe`."""
        def compute():
            home = Path(os.path.expanduser("~")) / ".lmod.d"
            system = os.environ.get("LMOD_SYSTEM_NAME", "")
            for path in ([home / f"{name}.{system}"] if system else []) + [home / name]:
                if path.is_file():
                    entries = re.findall(r'fullName"?\]?\s*=\s*"([^"]+)",.*?loadOrder"?\]?\s*=\s*(-?\d+),.*?status"?\]?\s*=\s*"(\w+)"',
                                         path.read_text(errors="replace"), re.S)
                    loaded = sorted((int(order), full) for full, order, status in entries
                                    if status == "active" and int(order) > 0)
                    if loaded:
                        return [full for _, full in loaded]
            return re.findall(r"^\s*\d+\)\s+(\S+)", self.lmod(f"module describe {shlex.quote(name)} 2>&1"), re.M)
        return self._cached("collection:" + name, compute)

    def module_prefix(self, module: str) -> str:
        """The install prefix of a module (from its PATH entry), or ""."""
        def compute():
            text = self.lmod(f"module show {shlex.quote(module)} 2>&1")
            match = re.search(r'prepend_path\(\s*"PATH"\s*,\s*"([^"]+?)/bin"', text)
            return match.group(1) if match else ""
        return self._cached("prefix:" + module, compute)


@dataclass
class ExecutableInfo:
    exists: bool
    executable: bool = False
    mpi_library: str = ""   # the libmpi the dynamic loader finds, or ""
    kokkos: bool = False    # Kokkos symbols in the binary (a VOLT_WITH_KOKKOS build)
    gpu_runtime: str = ""   # cuda, hip or "" (from the binary's libraries)


def inspect_executable(path: Path, module_lines: Optional[List[str]] = None) -> ExecutableInfo:
    """What an existing binary was built with: its MPI library and whether it has Kokkos and a GPU runtime.
    `module_lines` (the job's Lmod lines) run first, so that ldd resolves libraries the way the job will."""
    path = Path(path)
    if not path.is_file():
        return ExecutableInfo(False)
    info = ExecutableInfo(True, executable=bool(path.stat().st_mode & 0o111))
    load = "".join(f"{line} >/dev/null 2>&1; " for line in (module_lines or []))
    try:
        result = subprocess.run(["bash", "-c", load + "ldd " + shlex.quote(str(path))],
                                capture_output=True, text=True, timeout=60)
        for line in result.stdout.splitlines():
            parts = line.split("=>")
            library = parts[0].strip()
            target = parts[1].strip().split(" (")[0] if len(parts) > 1 else ""
            if re.match(r"libmpi(\.|_cxx|cxx)", library) and not info.mpi_library:
                info.mpi_library = target or library
            if library.startswith(("libcudart", "libcuda.")):
                info.gpu_runtime = "cuda"
            if library.startswith("libamdhip64"):
                info.gpu_runtime = "hip"
            if library.startswith("libkokkos"):
                info.kokkos = True
    except (OSError, subprocess.TimeoutExpired):
        pass
    if not info.kokkos:
        try:
            with open(path, "rb") as stream:
                tail = b""
                while True:
                    chunk = stream.read(1 << 24)
                    if not chunk:
                        break
                    if b"N6Kokkos" in tail + chunk:  # the mangled namespace: a Kokkos build
                        info.kokkos = True
                        break
                    tail = chunk[-16:]
        except OSError:
            pass
    return info
