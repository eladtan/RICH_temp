"""From a JobSpec to a checked job: the rank layout on the nodes, every problem found (errors stop a submission;
warnings are suboptimal choices the user must confirm; notes are information), the VOLT configuration with
inheritance applied, and the SLURM scripts."""

from __future__ import annotations

import copy
import hashlib
import math
import re
import shlex
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from . import features as feat
from .cluster import MPI_MODULE, NodeType, Partition, constraint_terms, inspect_executable, matches_constraint
from .context import Context, thunder
from .runs import Test, load_test
from .spec import MAIL_TYPES, JobSpec

MANAGED_ENV = {"VOLT_CONFIG", "OMP_NUM_THREADS"}  # the runner sets these from the feature choices


@dataclass
class Issue:
    level: str     # error, warning, note
    code: str
    message: str
    field: str = ""  # the spec field it is about ("slurm.cpus_per_task", "feature:rich.hydro", "env.X")


@dataclass
class Layout:
    nodes: int
    ntasks: int
    ranks_per_node: int
    ranks_on_last_node: int
    cpus_per_task: int
    gpus_per_task: int
    mem_per_rank_mb: int
    node: Optional[Dict]           # the kind of node planned for (the smallest the job fits)
    rank_cores: List[List[int]]    # on a full node: each rank's cores
    rank_sockets: List[List[int]]  # and their sockets
    gpus_per_node: int = 0         # GPUs the job asks SLURM for on each node
    rank_gpus: List[List[int]] = field(default_factory=list)  # on a full node: each rank's GPUs (shared ones repeat)


@dataclass
class Plan:
    spec: Dict
    issues: List[Issue]
    layout: Optional[Layout]
    partition: Optional[Dict]
    features: List[Dict]               # the hierarchy with each node's own setting and resolved execution
    dynamic_features: List[Dict]       # loops whose feature comes from a variable
    volt_config: str
    omp_threads: int
    job_name: str
    job_dir: str
    workdir: str
    binary: str                        # what the run executes (in the job directory)
    source_binary: str                 # what the build produces, or the given executable
    build_dir: str
    build_command: str
    build_script: str                  # the separate build job ("" when none)
    run_script: str
    bind_script: str                   # per-rank GPU binding wrapper ("" without GPUs)
    test: Optional[Dict] = None
    program_args: str = ""             # the program's command line after the binary
    loaded_modules: List[str] = field(default_factory=list)  # what the job has loaded: collection, then added
    mpi_module: str = ""               # the MPI module among them
    parallel: bool = True              # an MPI build (run with the launcher) or a serial one (run directly)
    access: Dict = field(default_factory=dict)  # the accounts and QOS the user may use on the partition

    @property
    def errors(self) -> List[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> List[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["ok"] = self.ok
        data["errors"] = [asdict(i) for i in self.errors]
        data["warnings"] = [asdict(i) for i in self.warnings]
        data["notes"] = [asdict(i) for i in self.issues if i.level == "note"]
        return data


def parse_memory_mb(text: str) -> int:
    return thunder().parse_slurm_memory_mb(text) if text else 0


def time_seconds(text: str) -> int:
    return thunder().parse_slurm_time_limit(text)


def build_flags_known(repo_root: Path) -> List[str]:
    """The flags build_rich.sh accepts, read from its case statement (what its tab completion does), without the
    ones the runner sets itself."""
    script = repo_root / "build_rich.sh"
    if not script.is_file():
        return []
    flags = re.findall(r"^\s+(--[A-Za-z_-]+=?)\*?\)", script.read_text(), re.M)
    return sorted({f for f in flags if f.rstrip("=") not in ("--test_name", "--build-subdir", "--jobs")})


def _ranges(numbers: List[int]) -> str:
    if not numbers:
        return ""
    parts, start, prev = [], numbers[0], numbers[0]
    for n in numbers[1:] + [None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        parts.append(f"{start}" if start == prev else f"{start}-{prev}")
        if n is not None:
            start = prev = n
    return ",".join(parts)


def _divisors(n: int) -> List[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def default_job_dir(context: Context, name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return context.jobs_dir / f"{stamp}-{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}"


def make_plan(context: Context, spec: JobSpec, job_dir: Optional[Path] = None) -> Plan:
    spec = copy.deepcopy(spec)
    site = context.site
    issues: List[Issue] = []

    def add(level: str, code: str, message: str, where: str = "") -> None:
        issues.append(Issue(level, code, message, where))

    # ---- the test -------------------------------------------------------------------------------------------
    test: Optional[Test] = None
    if spec.test:
        test = load_test(context.runs_dir, spec.test, context.repo_root)
        if test is None:
            add("error", "test.missing", f"There is no test runs/{spec.test}.", "test")
    elif spec.build.mode == "compile":
        add("error", "test.none", "Choose a test from runs/ to compile.", "test")
    job_name = spec.name or spec.test or Path(spec.build.executable or "rich").name
    job_dir = Path(job_dir) if job_dir else default_job_dir(context, job_name)

    # ---- partition and node ---------------------------------------------------------------------------------
    partitions = context.slurm.partitions()
    partition: Optional[Partition] = None
    if not partitions:
        add("note", "slurm.unavailable", "SLURM did not answer (scontrol): nodes, cores and limits are not checked.")
    else:
        if not spec.slurm.partition and site.default_partition and context.slurm.partition(site.default_partition):
            spec.slurm.partition = site.default_partition
        partition = context.slurm.partition(spec.slurm.partition)
        if partition is None:
            add("error", "partition.missing", f"There is no partition '{spec.slurm.partition}'.", "slurm.partition")
        else:
            spec.slurm.partition = partition.name
    if partition and spec.slurm.nodelist:
        chosen = partition.restricted(context.slurm.hostnames(spec.slurm.nodelist))
        if not chosen.node_types:
            add("error", "nodelist.outside", f"No node of {spec.slurm.nodelist} is in partition {partition.name}.",
                "slurm.nodelist")
        else:
            partition = chosen
    if partition and spec.slurm.exclude:
        rest = partition.restricted(context.slurm.hostnames(spec.slurm.exclude), excluded=True)
        if rest.node_types:
            partition = rest
    if partition and spec.slurm.constraint:
        terms = constraint_terms(spec.slurm.constraint)
        known_features = set(partition.features)
        unknown = sorted({f for alternative in terms for f in alternative} - known_features)
        if unknown and known_features:
            add("error", "constraint.unknown", f"No node of partition {partition.name} has the feature(s) "
                f"{', '.join(unknown)} (its features: {', '.join(sorted(known_features))}).", "slurm.constraint")
        names = [n.name for n in context.slurm.nodes() if partition.name in n.partitions
                 and matches_constraint(n.features, terms)]
        chosen = partition.restricted(names)
        if chosen.node_types:
            partition = chosen
        elif not unknown:
            add("error", "constraint.none", f"No node of partition {partition.name} (left after the node list and "
                f"exclusions) matches the constraint '{spec.slurm.constraint}'.", "slurm.constraint")
    if partition and partition.state and partition.state.upper() != "UP":
        add("error", "partition.down", f"Partition {partition.name} is {partition.state}.", "slurm.partition")

    # ---- features (read from the code) ----------------------------------------------------------------------
    test_dir = context.runs_dir / spec.test if spec.test else None
    scan = feat.scan(context.repo_root, test_dir)
    tree = scan.tree()
    known = {node_["name"] for node_ in tree}
    for name in spec.features:
        if name not in known:
            add("warning", "feature.unknown", f"'{name}' is not a feature or group in the code (no VOLT loop uses "
                f"it or anything below it): its setting has no effect.", f"feature:{name}")

    # ---- an MPI build or a serial one --------------------------------------------------------------------------
    collection = spec.module_collection or site.default_collection
    collection = "" if collection == "none" else collection
    build_config = spec.build.config or context.default_build_config
    spec.build.config = build_config
    executable_info = None
    if spec.build.mode == "executable" and spec.build.executable:
        path = Path(spec.build.executable).expanduser()
        if not path.is_absolute():
            path = (context.repo_root / path).resolve()
        executable_info = inspect_executable(path, _module_lines(context, spec, collection))
    if spec.build.mode == "compile":
        parallel = context.is_parallel(build_config)
    else:  # an executable is an MPI program when it links libmpi (unknown: assume it is)
        parallel = not (executable_info and executable_info.exists and executable_info.executable
                        and not executable_info.mpi_library)

    # ---- ranks, cores and GPUs, on the kind of node the job fits --------------------------------------------
    s = spec.slurm
    nodes = max(1, s.nodes)
    asked_gpus = s.gpus_per_task  # GPUs per rank the user asked for (0: what the GPU features need)
    mem_rank = 0
    if re.fullmatch(r"\s*\d+(\.\d+)?\s*", s.mem_per_rank or ""):  # a bare number is GB
        s.mem_per_rank = s.mem_per_rank.strip() + "G"
    if s.mem_per_rank:
        mem_rank = parse_memory_mb(s.mem_per_rank)
        if mem_rank <= 0:
            add("error", "memory.invalid", f"'{s.mem_per_rank}' is not a memory size (e.g. 4G, 1500M).",
                "slurm.mem_per_rank")

    def layout_on(kind: Optional[NodeType]):
        """Ranks per node, ranks, cores per rank, resolved features, GPU features and GPUs per rank on nodes of
        `kind` (what is left automatic follows the node's sockets and cores)."""
        kind_cores = kind.cores if kind else 0
        if s.ntasks_per_node > 0:
            ranks_per_node = s.ntasks_per_node
        elif s.ntasks > 0:
            ranks_per_node = math.ceil(s.ntasks / nodes)
        elif not parallel:
            ranks_per_node = 1
        elif s.cpus_per_task > 0:  # fill the node
            ranks_per_node = max(1, kind_cores // s.cpus_per_task) if kind_cores else 1
        else:
            ranks_per_node = kind.sockets if kind else 1
        cores_per_rank = s.cpus_per_task if s.cpus_per_task > 0 else \
            (max(1, kind_cores // ranks_per_node) if kind_cores else 1)
        result = feat.resolve(scan.features.keys(), spec.features, cores_per_rank, s.gpus_per_task or 1)
        on_gpu = sorted(name for name, r in result.items() if r.backend == "gpu")
        gpus_per_rank = s.gpus_per_task or (max(result[name].gpus for name in on_gpu) if on_gpu else 0)
        return (ranks_per_node, s.ntasks if s.ntasks > 0 else nodes * ranks_per_node, cores_per_rank, result,
                on_gpu, gpus_per_rank)

    def misfits(kind: NodeType, values) -> List[str]:
        """Why the job cannot run on nodes of `kind` (empty when it can; ranks sharing GPUs still fit)."""
        ranks_per_node, _, cores_per_rank, _, on_gpu, gpus_per_rank = values
        reasons = []
        if ranks_per_node * cores_per_rank > kind.cores:
            reasons.append(f"{ranks_per_node} ranks x {cores_per_rank} cores > {kind.cores} cores")
        if (on_gpu or asked_gpus) and kind.gpus == 0:
            reasons.append("no GPUs")
        elif (on_gpu or asked_gpus) and gpus_per_rank > kind.gpus:
            reasons.append(f"{gpus_per_rank} GPUs per rank > {kind.gpus}")
        if mem_rank and kind.memory_mb and mem_rank * ranks_per_node > kind.memory_mb:
            reasons.append(f"{mem_rank * ranks_per_node} MB > {kind.memory_mb} MB")
        if kind.count < nodes:
            reasons.append(f"only {kind.count} such node(s)")
        return reasons

    def shares_gpus(kind: NodeType, values) -> bool:
        ranks_per_node, _, _, _, on_gpu, gpus_per_rank = values
        return bool(on_gpu or asked_gpus) and 0 < kind.gpus < ranks_per_node * gpus_per_rank

    def describe(kind: NodeType) -> str:
        names = ", ".join(kind.names[:3]) + ("..." if len(kind.names) > 3 else "")
        return (f"{kind.count} x {kind.cores} cores" + (f", {kind.gpus} GPU {kind.gpu_type}".rstrip()
                                                         if kind.gpus else "") + (f" ({names})" if names else ""))

    node: Optional[NodeType] = None
    kinds = sorted(partition.node_types, key=lambda k: (k.cores, k.gpus, k.memory_mb)) if partition else []
    options = [(kind, layout_on(kind)) for kind in kinds]
    options = [(kind, values, misfits(kind, values), shares_gpus(kind, values)) for kind, values in options]
    choice = (next((o for o in options if not o[2] and not o[3]), None)  # fits, every rank its own GPUs
              or next((o for o in options if not o[2]), None)            # fits, ranks share GPUs
              or (options[-1] if options else None))                    # fits nowhere: the largest, for the errors
    if choice:
        node, values = choice[0], choice[1]
    else:
        values = layout_on(None)
    if len(kinds) > 1 and choice:
        # without sharing, the job asks SLURM for every rank's GPUs, so nodes where ranks would share are out
        fits = [o for o in options if not o[2] and (choice[3] or not o[3])]
        other = [(o[0], o[1], o[2] or [f"its {o[0].gpus} GPU(s) would be shared by the ranks"], o[3])
                 for o in options if o not in fits]
        if fits and (other or len({(o[0].cores, o[0].sockets, o[0].gpus) for o in fits}) > 1):
            text = f"Partition {partition.name} has {len(kinds)} kinds of nodes; this job fits on " + \
                "; ".join(describe(o[0]) for o in fits)
            if other:
                text += ", not on " + "; ".join(f"{describe(o[0])}: {', '.join(o[2])}" for o in other)
            text += f". SLURM places it only on nodes that fit; the plan is for the {node.cores}-core nodes"
            if len(fits) > 1:
                text += " (on larger ones the extra cores or GPUs stay idle; the node list picks one kind)"
            add("note", "partition.node_types", text + ".", "slurm.partition")
    per_node, ntasks, threads, resolved, gpu_features, gpus = values
    sockets = node.sockets if node else 1
    cores = node.cores if node else 0
    per_socket = node.cores_per_socket if node else 0
    if s.cpus_per_task <= 0:
        add("note", "layout.cpus_default", f"Each rank gets {threads} cores (the node's {cores or '?'} cores over "
            f"{per_node} ranks).", "slurm.cpus_per_task")
    s.nodes, s.ntasks, s.ntasks_per_node, s.cpus_per_task, s.gpus_per_task = nodes, ntasks, per_node, threads, gpus
    if not parallel and (ntasks > 1 or nodes > 1):
        what = f"build configuration {build_config}" if spec.build.mode == "compile" else "the executable (no libmpi)"
        add("error", "layout.serial_build", f"{what[0].upper() + what[1:]} is serial: it runs as one process on one "
            f"node, not {ntasks} ranks on {nodes} node(s). Choose an MPI configuration, or 1 node and 1 rank.",
            "build.config" if spec.build.mode == "compile" else "slurm.ntasks")
    elif ntasks > nodes * per_node:
        add("error", "layout.too_many_ranks", f"{ntasks} ranks do not fit on {nodes} node(s) with {per_node} ranks "
            f"each: raise the nodes or the ranks per node.", "slurm.ntasks")
    elif ntasks <= (nodes - 1) * per_node:
        add("error", "layout.empty_node", f"{ntasks} ranks at {per_node} per node fill only "
            f"{math.ceil(ntasks / per_node)} of the {nodes} nodes: lower the nodes.", "slurm.nodes")
    last = ntasks - (nodes - 1) * per_node
    if 0 < last < per_node and ntasks <= nodes * per_node:
        add("warning", "layout.uneven", f"The last node gets {last} ranks and the others {per_node}: its cores "
            f"stay partly idle and the load per node differs.", "slurm.ntasks")

    # cores and sockets of the ranks on a full node (SLURM's block placement: consecutive cores per rank)
    rank_cores: List[List[int]] = []
    rank_sockets: List[List[int]] = []
    if node:
        for rank in range(per_node):
            these = list(range(rank * threads, (rank + 1) * threads))
            rank_cores.append(these)
            rank_sockets.append(sorted({c // per_socket for c in these if c < cores}))
        used = per_node * threads
        if used > cores:
            add("error", "layout.oversubscribed", f"{per_node} ranks x {threads} cores = {used} cores, but a node "
                f"of {partition.name} has {cores}.", "slurm.cpus_per_task")
        elif used < cores:
            level = "warning" if s.exclusive else "note"
            add(level, "layout.idle_cores", f"{per_node} ranks x {threads} cores use {used} of a node's {cores} "
                f"cores; {cores - used} stay idle" + ("." if s.exclusive else " (or go to other jobs: the job is "
                                                       "not exclusive)."), "slurm.cpus_per_task")
        if sockets > 1 and threads > per_socket:
            add("warning", "numa.rank_spans_sockets",
                f"You have {threads} threads per rank, but a socket has {per_socket} cores: every rank spans "
                f"{min(sockets, math.ceil(threads / per_socket))} sockets, and threads on the socket that does not hold the rank's "
                f"memory run slower (NUMA; RICH's hydro loops run 2.5-3x slower at 1x16 than 2x8 on 2-socket nodes). "
                f"Are you sure? One rank per socket ({sockets} per node x {per_socket} threads) avoids it.",
                "slurm.cpus_per_task")
        elif sockets > 1 and used <= cores:
            straddling = [rank for rank, sk in enumerate(rank_sockets) if len(sk) > 1]
            if straddling:
                examples = ", ".join(f"rank {r} on cores {_ranges(rank_cores[r])}" for r in straddling[:3])
                fits = [d for d in _divisors(per_socket) if d > 1]
                add("warning", "numa.rank_straddles",
                    f"You have {threads} threads per rank on {per_socket}-core sockets: {len(straddling)} rank(s) of "
                    f"each node have threads on two sockets ({examples}), and those threads run on a different "
                    f"socket than the rank's memory. Are you sure? A thread count dividing {per_socket} "
                    f"({', '.join(map(str, fits))}) keeps every rank on one socket.", "slurm.cpus_per_task")
            else:
                per_socket_ranks = [sum(1 for sk in rank_sockets if sk and sk[0] == socket)
                                    for socket in range(sockets)]
                if per_node > 1 and len(set(per_socket_ranks)) > 1:
                    add("note", "numa.unbalanced", "Ranks per socket: " + ", ".join(
                        f"socket {i}: {n}" for i, n in enumerate(per_socket_ranks)) + " (memory bandwidth differs).",
                        "slurm.ntasks_per_node")
        if node.threads_per_core > 1:
            add("note", "layout.smt", f"Nodes have {node.threads_per_core} hardware threads per core; the runner "
                f"asks SLURM for {threads * node.threads_per_core} CPUs per rank to get {threads} cores.")

    # memory
    if mem_rank > 0 and node and node.memory_mb and mem_rank * per_node > node.memory_mb:
        add("error", "memory.too_much", f"{per_node} ranks x {mem_rank} MB = {mem_rank * per_node} MB, but a "
            f"node has {node.memory_mb} MB.", "slurm.mem_per_rank")
    # GPUs: ranks may share a GPU (a warning); a rank cannot have more GPUs than its node
    gres = 0
    rank_gpus: List[List[int]] = []
    if gpu_features or asked_gpus:
        listed = ", ".join(gpu_features[:6]) + ("..." if len(gpu_features) > 6 else "")
        if node and node.gpus == 0:
            what = f"GPU features ({listed})" if gpu_features else f"{gpus} GPU(s) per rank"
            add("error", "gpu.none", f"{what} on partition {partition.name}, whose nodes have no GPUs.",
                f"feature:{gpu_features[0]}" if gpu_features else "slurm.gpus_per_task")
        elif not gpu_features:
            add("warning", "gpu.no_feature", f"You ask for {gpus} GPU(s) per rank, but no VOLT feature runs on the "
                f"GPU (section 4: every feature resolves to serial or openmp), so VOLT's loops leave the GPUs idle. "
                f"Set a feature or group (e.g. storm) to gpu, or GPUs per rank to 0. Are you sure?",
                "slurm.gpus_per_task")
        elif node and gpus > node.gpus:
            add("error", "gpu.too_many", f"Each rank asks for {gpus} GPUs, but a node has {node.gpus}.",
                "slurm.gpus_per_task")
        gres = min(per_node * gpus, node.gpus) if node and node.gpus else per_node * gpus
        if gres:
            rank_gpus = [[(rank * gpus + i) % gres for i in range(gpus)] for rank in range(per_node)]
        if node and 0 < node.gpus < per_node * gpus and gpus <= node.gpus:
            sharing: Dict[int, List[int]] = {}
            for rank, ids in enumerate(rank_gpus):
                for gpu in ids:
                    sharing.setdefault(gpu, []).append(rank)
            shared = "; ".join(f"GPU {gpu}: ranks {', '.join(map(str, ranks))}"
                               for gpu, ranks in sorted(sharing.items()) if len(ranks) > 1)
            add("warning", "gpu.shared", f"{per_node} ranks x {gpus} GPU(s) on nodes with {node.gpus}: ranks share "
                f"GPUs ({shared}, on each node). This runs, but the ranks' kernels and memory compete on each "
                f"shared GPU. Are you sure?", "slurm.gpus_per_task")
        elif node and per_node * gpus < node.gpus:
            add("warning" if s.exclusive else "note", "gpu.idle", f"{per_node} ranks x {gpus} GPUs use "
                f"{per_node * gpus} of a node's {node.gpus} GPUs" +
                ("." if s.exclusive else " (the job asks SLURM only for those)."), "slurm.gpus_per_task")
        if gres and nodes > 1 and site.gpu_multinode_warning:
            add("warning", "gpu.multinode", f"{site.gpu_multinode_warning} Are you sure?", "slurm.nodes")
    elif node and node.gpus > 0:
        add("warning", "gpu.unused", f"Nodes of {partition.name} have {node.gpus} GPU(s) and no feature runs on "
            f"the GPU.", "features")

    # time and size limits
    run_time = s.time.strip()
    if run_time:
        try:
            seconds = time_seconds(run_time)
            if partition and partition.max_time_seconds and seconds > partition.max_time_seconds:
                add("error", "time.too_long", f"{run_time} is more than partition {partition.name}'s limit "
                    f"({partition.max_time}).", "slurm.time")
        except Exception as error:
            add("error", "time.invalid", str(error).replace("SLURM_TIME_LIMIT", "The time limit"), "slurm.time")
    elif partition and partition.default_time and partition.max_time_seconds:
        run_time = partition.max_time  # without --time SLURM would cap the job at the partition's default time
    try:
        if time_seconds(spec.build.time) <= 0:
            raise ValueError("SLURM_TIME_LIMIT must be positive")
    except Exception as error:
        add("error", "build.time", str(error).replace("SLURM_TIME_LIMIT", "The build time"), "build.time")
    if partition and partition.total_nodes and nodes > partition.total_nodes:
        add("error", "nodes.too_many", f"Partition {partition.name} has {partition.total_nodes} nodes.", "slurm.nodes")
    if partition and partition.max_nodes and nodes > partition.max_nodes:
        add("error", "nodes.limit", f"Partition {partition.name} allows {partition.max_nodes} nodes per job.",
            "slurm.nodes")

    # ---- feature choices against the rank -------------------------------------------------------------------
    # judged where the user set something (a feature or a group), not once per feature that inherits it
    set_here = feat.resolve(list(spec.features), spec.features, threads, gpus or 1)
    for name in sorted(spec.features):
        r = set_here[name]
        if r.backend == "openmp" and r.threads > threads:
            add("warning", "feature.oversubscribed", f"{name} runs {r.threads} threads on ranks of {threads} cores: "
                f"its threads share cores. Are you sure?", f"feature:{name}")
    code_features = [name for name in resolved if name != feat.DEFAULT]
    widest = max([resolved[name].threads for name in code_features if resolved[name].backend != "serial"] or [1])
    if threads > 1 and code_features and widest < threads:
        add("warning", "feature.idle_cores", f"Each rank has {threads} cores, but no feature uses more than {widest} "
            f"thread(s): {threads - widest} cores per rank stay idle. Lower slurm.cpus_per_task or raise the "
            f"threads.", "slurm.cpus_per_task")
    serial = [name for name in code_features if resolved[name].backend == "serial"]
    if serial and threads > 1:
        sources = sorted({resolved[name].origin.get("backend", name) for name in serial})
        add("note", "feature.serial", f"{len(serial)} feature(s) run serially (set at {', '.join(sources)}): "
            f"{threads - 1} of each rank's cores wait during their loops.", f"feature:{sources[0]}")
    omp_threads = max(r.threads for r in resolved.values())

    # ---- modules and MPI: a collection, then more modules; the MPI is the last MPI module among them ----------
    spec.module_collection = collection or "none"
    loaded: List[str] = []
    if collection:
        known_collections = context.slurm.collections()
        if known_collections and collection not in known_collections:
            add("error", "modules.collection_missing", f"You have no module collection '{collection}' (module "
                f"savelist: {', '.join(known_collections)}).", "module_collection")
        loaded = list(context.slurm.collection_modules(collection))
        stale = [m for m in loaded if not context.slurm.has_module(m)]
        if stale:
            add("error", "modules.collection_stale", f"Collection {collection} loads {', '.join(stale)}, which Lmod "
                f"no longer has: `module restore {collection}` fails and loads nothing. Choose another collection "
                f"(or save this one again).", "module_collection")
    for module in spec.modules:
        if not context.slurm.has_module(module):
            add("error", "modules.missing", f"Lmod has no module '{module}'.", "modules")
        family = module.split("/")[0]
        loaded = [m for m in loaded if m.split("/")[0] != family] + [module]  # Lmod swaps one of the same name
    mpi_module = next((m for m in reversed(loaded) if MPI_MODULE.search(m)), "")
    if parallel and not mpi_module and ntasks > 1:
        add("warning", "modules.no_mpi", "No MPI module among the collection's modules and the ones added: the job "
            "uses whatever mpirun is on the default PATH. Are you sure?", "modules")
    launcher = spec.mpi.launcher or site.default_launcher or "mpirun"
    spec.mpi.launcher = launcher
    launcher_name = Path(launcher).name if parallel else ""
    if parallel and "/" in launcher:
        if not Path(launcher).is_file():
            add("error", "mpi.launcher_missing", f"{launcher} does not exist.", "mpi.launcher")
        elif mpi_module:
            prefix = context.slurm.module_prefix(mpi_module)
            if prefix and not str(Path(launcher).resolve()).startswith(str(Path(prefix).resolve())):
                add("warning", "mpi.launcher_mismatch", f"The launcher {launcher} is not from module {mpi_module} "
                    f"({prefix}). Are you sure? A launcher of another MPI than the binary's fails or runs "
                    f"{ntasks} separate single-rank programs.", "mpi.launcher")
    if launcher_name == "mpirun" and threads > 1 and re.search(r"openmpi/5", mpi_module or launcher, re.I) \
            and "bind" not in spec.mpi.launcher_args:
        add("warning", "mpi.ompi5_unbound", f"With Open MPI 5 the ranks are left unbound (it takes cores per rank "
            f"only on the command line); add e.g. '--map-by ppr:{per_node}:node:PE={threads} --bind-to core' to "
            f"the launcher arguments.", "mpi.launcher_args")

    # ---- build or executable --------------------------------------------------------------------------------
    build_dir = source_binary = build_command = ""
    flags = list(spec.build.flags)
    if spec.build.mode == "compile":
        if build_config not in context.build_configs:
            add("error", "build.config", f"Unknown build configuration '{build_config}' (one of "
                f"{', '.join(context.build_configs)}).", "build.config")
        known_flags = build_flags_known(context.repo_root)
        for flag in flags:
            head = flag.split("=", 1)[0] + ("=" if "=" in flag else "")
            if known_flags and head not in known_flags:
                add("error", "build.flag", f"build_rich.sh does not take {flag}.", "build.flags")
        if gpu_features and context.gpu_build_flag not in flags:
            flags.append(context.gpu_build_flag)
            add("note", "build.gpu", f"GPU features need Kokkos in VOLT: the build adds {context.gpu_build_flag}.",
                "build.flags")
        other = [f for f in flags if f != context.gpu_build_flag]
        subdir = "runner-" + (spec.test or "none")
        if context.gpu_build_flag in flags:
            subdir += "-gpu"
        if other:
            subdir += "-" + hashlib.sha1(" ".join(sorted(other)).encode()).hexdigest()[:8]
        build_path = context.repo_root / "build" / build_config / subdir
        build_dir = str(build_path)
        source_binary = str(build_path / f"rich_{build_config}")
        jobs = "${SLURM_CPUS_PER_TASK:-$(nproc)}"
        build_command = (f"flock {shlex.quote(str(build_path.parent / (subdir + '.lock')))} "
                         f"./build_rich.sh {build_config} --test_name={shlex.quote(spec.test)} "
                         f"--build-subdir={subdir} " + " ".join(shlex.quote(f) for f in flags) +
                         f" --jobs={jobs}").replace("  ", " ")
        if spec.build.where not in ("separate", "job"):
            add("error", "build.where", "build.where is 'separate' or 'job'.", "build.where")
        if spec.build.where == "job" and nodes > 1:
            add("warning", "build.in_multinode_job", f"Compiling inside the run job keeps {nodes - 1} node(s) idle "
                f"while one compiles; a separate build job does not.", "build.where")
    elif spec.build.mode == "executable":
        source_binary = spec.build.executable
        if not source_binary:
            add("error", "executable.none", "Give the executable to run.", "build.executable")
        else:
            path = Path(source_binary).expanduser()
            if not path.is_absolute():
                path = (context.repo_root / path).resolve()
            source_binary = str(path)
            info = executable_info
            if not info.exists:
                add("error", "executable.missing", f"{path} does not exist.", "build.executable")
            elif not info.executable:
                add("error", "executable.mode", f"{path} is not executable.", "build.executable")
            else:
                if mpi_module and info.mpi_library:
                    prefix = context.slurm.module_prefix(mpi_module)
                    if prefix and not info.mpi_library.startswith(str(Path(prefix).resolve())) \
                            and not info.mpi_library.startswith(prefix):
                        add("warning", "executable.mpi_mismatch", f"The executable links {info.mpi_library}, which is "
                            f"not from module {mpi_module} ({prefix}). Are you sure? Running with another MPI than "
                            f"the build's usually fails at start.", "modules")
                elif info.mpi_library == "" and ntasks > 1:
                    add("note", "executable.no_mpi", "No libmpi found in the executable's libraries (static, or "
                        "not an MPI build).", "build.executable")
                if gpu_features and not info.kokkos:
                    add("warning", "executable.no_kokkos", f"The executable has no Kokkos (built without "
                        f"{context.gpu_build_flag}): GPU features ({', '.join(gpu_features)}) run on host threads.",
                        "build.executable")
                if gpu_features and info.kokkos and not info.gpu_runtime:
                    add("note", "executable.kokkos_host", "The executable has Kokkos but links no CUDA/HIP runtime "
                        "(static, or an OpenMP Kokkos): check that its GPU features reach the GPU.",
                        "build.executable")
    else:
        add("error", "build.mode", "build.mode is 'compile' or 'executable'.", "build.mode")

    # ---- account and QOS (sacctmgr): allowed on the partition, and within the QOS limits ---------------------
    access = context.slurm.partition_access(partition.name) if partition else {}
    account = s.account or site.account
    if access.get("accounts"):
        if account and account not in access["accounts"]:
            add("error", "account.not_allowed", f"You cannot submit with account '{account}' on {partition.name} "
                f"(yours: {', '.join(access['accounts'])}).", "slurm.account")
        allowed_qos = access["qos"].get(account or access["default_account"], [])
        if s.qos and allowed_qos and s.qos not in allowed_qos:
            add("error", "qos.not_allowed", f"QOS '{s.qos}' is not yours on {partition.name} (yours: "
                f"{', '.join(allowed_qos)}).", "slurm.qos")
        qos = s.qos or access["default_qos"].get(account or access["default_account"], "")
        limits = access.get("qos_limits", {}).get(qos, {})
        cpus = nodes * (cores * (node.threads_per_core if node else 1) if s.exclusive and cores
                        else per_node * threads * (node.threads_per_core if node else 1))
        asked = {"cpu": cpus, "gres/gpu": gres * nodes, "node": nodes}
        for key, scope in (("max_tres_per_user", "per user"), ("group_tres", "for all its jobs together")):
            for resource, limit in limits.get(key, {}).items():
                if resource in asked and asked[resource] > limit:
                    what = {"cpu": "CPUs", "gres/gpu": "GPUs", "node": "nodes"}[resource]
                    extra = " (an exclusive job counts its nodes' every CPU)" if resource == "cpu" and s.exclusive \
                        else ""
                    add("error", "qos.limit", f"QOS {qos} allows {limit} {what} {scope}; this job takes "
                        f"{asked[resource]}{extra}: it would wait forever.", "slurm.qos")
        if limits.get("max_wall") and run_time:
            try:
                if time_seconds(run_time) > time_seconds(limits["max_wall"]):
                    add("error", "qos.wall", f"QOS {qos} allows {limits['max_wall']} per job, not {run_time}.",
                        "slurm.time")
            except Exception:
                pass

    # ---- mail ---------------------------------------------------------------------------------------------------
    mail_types: List[str] = []
    if spec.mail.enabled:
        mail_types = [m.strip().upper() for m in spec.mail.types if m.strip()]
        bad = [m for m in mail_types if m not in MAIL_TYPES]
        if bad:
            add("error", "mail.type", f"Mail types are {', '.join(MAIL_TYPES)}, not {', '.join(bad)}.", "mail.types")
        if not mail_types:
            add("error", "mail.none", "Choose when to mail (e.g. END, FAIL), or turn mail off.", "mail.types")
        if not spec.mail.user.strip():
            add("note", "mail.default_user", "No address: SLURM mails your user name on the cluster, which reaches "
                "you only if the cluster forwards its mail.", "mail.user")
        elif not re.fullmatch(r"[^@\s,]+(@[^@\s,]+\.[^@\s,]+)?", spec.mail.user.strip()):
            add("error", "mail.user", f"'{spec.mail.user}' is not a mail address.", "mail.user")

    # ---- environment ----------------------------------------------------------------------------------------
    # {job_dir} and {test} in values become the job's directory and test ($VARIABLES expand in the job)
    env = {key: value.replace("{job_dir}", str(job_dir)).replace("{test}", spec.test or "")
           for key, value in spec.env.items()}
    for name in sorted(MANAGED_ENV & set(env)):
        add("warning", "env.managed", f"{name} is set by the runner from the feature choices; your value replaces "
            f"it. Are you sure?", f"env.{name}")
    if test:
        for name in test.required_env():
            if not env.get(name):
                example = site.output_dir_example if name == "RICH_OUTPUT_DIR" else ""
                hint = f" (e.g. {example}, where {{job_dir}} is the job's directory)" if example else ""
                add("error", "env.required", f"runs/{spec.test} requires {name}{hint}.", f"env.{name}")

    program_args = _program_arguments(spec, test, add)

    workdir = spec.workdir or (str(context.runs_dir / spec.test) if spec.test else str(job_dir))
    binary = str(job_dir / "rich")

    # ---- scripts --------------------------------------------------------------------------------------------
    uses_gpu = bool(gpu_features)
    setup = _setup_lines(context, spec, collection, uses_gpu)
    tpc = node.threads_per_core if node else 1
    header = [f"--job-name={job_name}"]
    if s.partition:
        header.append(f"--partition={s.partition}")
    header += [f"--nodes={nodes}", f"--ntasks={ntasks}", f"--ntasks-per-node={per_node}",
               f"--cpus-per-task={threads * tpc}"]
    if run_time:
        header.append(f"--time={run_time}")
    if mem_rank > 0:
        header.append(f"--mem={mem_rank * per_node}M")
    if gres:
        header.append(f"--gres=gpu:{gres}")
    for flag, value in (("account", account), ("qos", s.qos), ("constraint", s.constraint),
                        ("nodelist", s.nodelist), ("exclude", s.exclude)):
        if value:
            header.append(f"--{flag}={value}")
    if s.exclusive:
        header.append("--exclusive")
    mail_header = []
    if mail_types:
        mail_header = ([f"--mail-user={spec.mail.user.strip()}"] if spec.mail.user.strip() else [])
        header += [f"--mail-type={','.join(mail_types)}"] + mail_header
    header += list(site.sbatch_args) + list(s.extra)
    header.append(f"--output={job_dir}/run_%j.out")

    lines = ["#!/bin/bash"] + [f"#SBATCH {h}" for h in header] + [
        f"# Generated by runner/rich-runner: {job_dir}/spec.json",
        'set -eo pipefail',
        ': "${SLURM_JOB_ID:?submit this script with sbatch}"',
        *setup,
    ]
    if spec.build.mode == "compile" and spec.build.where == "job":
        lines += ["", "# ---- build", f"cd {shlex.quote(str(context.repo_root))}", build_command,
                  f"ln -f {shlex.quote(source_binary)} {shlex.quote(binary)} 2>/dev/null || "
                  f"cp {shlex.quote(source_binary)} {shlex.quote(binary)}"]
    lines += ["", "# ---- where each VOLT feature runs (see volt.conf)",
              f"export VOLT_CONFIG={shlex.quote(str(job_dir / 'volt.conf'))}",
              f"export OMP_NUM_THREADS={omp_threads}"]
    lines += [f"export {key}={_quote_env(value)}" for key, value in site.env.items() if key not in env]
    if threads > 1 and launcher_name == "mpirun":
        lines.append(thunder().shell_thread_binding(threads))
    if env:
        lines.append("")
        lines.append("# ---- the job's environment")
        lines += [f"export {key}={_quote_env(value)}" for key, value in env.items()]
        for name in context.config.get("create_dirs_for_env", []):
            if name in env:
                lines.append(f'mkdir -p "${name}"')
    launch = _launch_command(launcher, launcher_name, ntasks, per_node, threads, spec.mpi.launcher_args,
                             (site.gpu_launcher_args_multinode if nodes > 1 and site.gpu_launcher_args_multinode
                              else site.gpu_launcher_args) if gres else "") if parallel else ""
    program = shlex.quote(binary)
    if gres:
        program = f"{shlex.quote(str(job_dir / 'bind_gpus.sh'))} {program}"
    lines += ["", "# ---- run", f"cd {shlex.quote(workdir)}",
              'printf "job %s on %s: %s ranks, %s cores each\\n" "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST" '
              '"$SLURM_NTASKS" "$SLURM_CPUS_PER_TASK"',
              f"{launch} {program} {program_args}".strip()]
    run_script = "\n".join(lines) + "\n"

    build_script = ""
    if spec.build.mode == "compile" and spec.build.where == "separate":
        build_partition = context.slurm.partition(spec.build.partition) if spec.build.partition else partition
        build_cpus = spec.build.cpus or ((build_partition.smallest().cores if build_partition and
                                         build_partition.smallest() else 0) or 8)
        build_header = [f"--job-name=build-{job_name}"]
        if build_partition:
            build_header.append(f"--partition={build_partition.name}")
        build_header += ["--nodes=1", "--ntasks=1", f"--cpus-per-task={build_cpus}", f"--time={spec.build.time}"]
        if account:
            build_header.append(f"--account={account}")
        if s.qos:
            build_header.append(f"--qos={s.qos}")
        if set(mail_types) & {"FAIL", "ALL"}:  # a failed build cancels the run, which then never mails
            build_header += ["--mail-type=FAIL"] + mail_header
        build_header.append(f"--output={job_dir}/build_%j.out")
        build_script = "\n".join(["#!/bin/bash"] + [f"#SBATCH {h}" for h in build_header] + [
            f"# Generated by runner/rich-runner: {job_dir}/spec.json",
            "set -eo pipefail", *setup, "",
            f"cd {shlex.quote(str(context.repo_root))}",
            f"mkdir -p {shlex.quote(str(Path(build_dir).parent))}",
            build_command,
            f"ln -f {shlex.quote(source_binary)} {shlex.quote(binary)} 2>/dev/null || "
            f"cp {shlex.quote(source_binary)} {shlex.quote(binary)}",
            f'echo "built {binary}"']) + "\n"

    bind_script = ""
    if gres:
        visible = site.gpu_visible_env
        bind_script = "\n".join([
            "#!/bin/bash",
            f"# Gives each rank {gpus} of the node's {gres} allocated GPU(s), by its rank on the node; with more",
            "# ranks than GPUs, ranks share them round-robin.",
            "local_rank=${OMPI_COMM_WORLD_LOCAL_RANK:-${SLURM_LOCALID:-${MPI_LOCALRANKID:-${PMI_LOCAL_RANK:-0}}}}",
            f'IFS=, read -ra all <<< "${{{visible}:-$(seq -s, 0 {max(gres, 1) - 1})}}"  # what SLURM allocated',
            "ids=\"\"",
            f"for ((i = 0; i < {gpus}; ++i)); do",
            f'    ids+="${{ids:+,}}${{all[$(( (local_rank * {gpus} + i) % ${{#all[@]}} ))]}}"',
            "done",
            f'export {visible}="$ids"',
            'exec "$@"']) + "\n"

    header_text = (f"VOLT configuration for {job_name} (runner/rich-runner). Settings not given for a feature are "
                   f"inherited from its parent (rich.hydro <- rich <- default).")
    volt_text = feat.volt_config(resolved, header_text)

    tree_out = []
    for item in tree:
        name = item["name"]
        own = spec.features.get(name)
        r = resolved.get(name) or feat.resolve([name], spec.features, threads, gpus or 1)[name]
        tree_out.append({**item, "setting": own.to_dict() if own else {},
                         "resolved": {"backend": r.backend, "threads": r.threads, "gpus": r.gpus,
                                      "origin": r.origin}})

    layout = Layout(nodes, ntasks, per_node, last, threads, gpus, mem_rank, asdict(node) if node else None,
                    rank_cores, rank_sockets, gres, rank_gpus)
    spec.build.flags = flags
    return Plan(spec=spec.to_dict(), issues=issues, layout=layout,
                partition=partition.to_dict() if partition else None, features=tree_out,
                dynamic_features=[asdict(d) for d in scan.dynamic], volt_config=volt_text, omp_threads=omp_threads,
                job_name=job_name, job_dir=str(job_dir), workdir=workdir, binary=binary,
                source_binary=source_binary, build_dir=build_dir, build_command=build_command,
                build_script=build_script, run_script=run_script, bind_script=bind_script,
                test=test.to_dict() if test else None, program_args=program_args, loaded_modules=loaded,
                mpi_module=mpi_module if parallel else "", parallel=parallel, access=access)


_INTEGER_TYPES = ("int", "long", "short", "size_t", "unsigned", "uint", "int32_t", "int64_t", "uint32_t", "uint64_t",
                  "std::size_t")


def _check_value(option, value: str) -> str:
    """Why `value` is not valid for `option`, or ""."""
    if "$" in value:  # expands in the job
        return ""
    cpp = option.type.replace("const", "").strip()
    if option.choices and value not in option.choices:
        return f"one of {', '.join(option.choices)}"
    try:
        if cpp in _INTEGER_TYPES or cpp.startswith("unsigned"):
            number = int(value)
            if (cpp.startswith("unsigned") or "size_t" in cpp or cpp.startswith("uint")) and number < 0:
                return "a non-negative integer"
        elif cpp in ("double", "float", "long double"):
            float(value)
        elif cpp == "bool" and value.lower() not in ("true", "false", "1", "0", "yes", "no", "on", "off"):
            return "true or false"
    except ValueError:
        return "an integer" if cpp in _INTEGER_TYPES or cpp.startswith("unsigned") else "a number"
    return ""


def _program_arguments(spec: JobSpec, test: Optional[Test], add) -> str:
    """The program's command line: the test's positionals in their order, its options (--name value, flags as
    --name), then the free-form arguments. Values are double-quoted, so $VARIABLES expand in the job."""
    parts: List[str] = []
    given = dict(spec.arguments)
    if test:
        positionals = [o.name for o in test.options if o.kind == "positional"]
        for option in test.options:
            value = given.pop(option.name, None)
            if value is None and option.kind == "positional":
                later_set = any(name in spec.arguments for name in positionals[positionals.index(option.name) + 1:])
                if not option.default:
                    add("error", "args.required", f"runs/{spec.test} needs its positional argument "
                        f"{option.name} ({option.help}).", f"arg:{option.name}")
                    continue
                if not later_set:
                    continue
                if not option.default_value:  # a later positional is set: this one's place must be filled
                    add("error", "args.positional_gap", f"Set {option.name} (its default, {option.default}, could "
                        f"not be read): a positional argument after it is set.", f"arg:{option.name}")
                    continue
                value = option.default_value
            if value is None:
                continue
            if option.kind == "flag":
                if value.lower() in ("1", "true", "yes", "on"):
                    parts.append(f"--{option.name}")
                continue
            problem = _check_value(option, value)
            if problem:
                shown = option.name if option.kind == "positional" else f"--{option.name}"
                add("error", "args.invalid", f"{shown} takes {problem} ({option.type}), not '{value}'.",
                    f"arg:{option.name}")
            shown = value if re.fullmatch(r"[A-Za-z0-9_./:=+,@%-]+", value) else _quote_env(value)
            parts.append(shown if option.kind == "positional" else f"--{option.name} {shown}")
    for name in given:
        add("error", "args.unknown", f"runs/{spec.test or '?'} has no argument '{name}'"
            + (" (it declares no ArgumentParser arguments)." if test and not test.options else "."), f"arg:{name}")
    if spec.args:
        parts.append(spec.args)
    return " ".join(parts)


def _quote_env(value: str) -> str:
    """Double quotes: $VARIABLES (e.g. $SLURM_JOB_ID) expand in the job, everything else is literal."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`") + '"'


def _module_lines(context: Context, spec: JobSpec, collection: str) -> List[str]:
    """Lmod: restore the collection, then load the added modules in order (one already loaded is not loaded again:
    Lmod would reload it with its dependencies, e.g. openmpi/4.1.6/gcc/12.3.0 swapping gcc/15.1.0 back to 12.3.0)."""
    lines = [f"source {shlex.quote(context.site.lmod_init)}"]
    if collection:
        lines.append(f"module restore {shlex.quote(collection)}")
    for module in spec.modules:
        quoted = shlex.quote(module)
        lines.append(f"module is-loaded {quoted} || module load {quoted}")
    return lines


def _setup_lines(context: Context, spec: JobSpec, collection: str, uses_gpu: bool) -> List[str]:
    site = context.site
    lines = ["", "# ---- environment"] + _module_lines(context, spec, collection)
    site_lines = list(site.setup) + (list(site.gpu_setup) if uses_gpu else [])
    lines += [line.replace("{repo}", str(context.repo_root)) for line in site_lines]
    lines += list(spec.setup)
    lines.append("hash -r")
    return lines


def _launch_command(launcher: str, name: str, ntasks: int, per_node: int, threads: int, extra: str,
                    gpu_extra: str) -> str:
    quoted = shlex.quote(launcher)
    if name == "srun":
        parts = [quoted, f"--ntasks={ntasks}", f"--ntasks-per-node={per_node}", f"--cpus-per-task={threads}",
                 "--cpu-bind=cores"]
    else:
        parts = [quoted, "-np", str(ntasks)]
    return " ".join(parts + [p for p in (gpu_extra, extra) if p])
